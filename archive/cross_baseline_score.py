#!/usr/bin/env python3
"""Score original/JPEG/VAE+JPEG branches with non-DDA detectors."""
import argparse
import csv
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def working_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class BranchDataset(Dataset):
    def __init__(self, records, transform, even_dimensions=False):
        self.records = records
        self.transform = transform
        self.even_dimensions = even_dimensions

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["path"]) as handle:
            image = handle.convert("RGB")
            if self.even_dimensions:
                width, height = image.size
                image = image.crop((0, 0, width - width % 2, height - height % 2))
            tensor = self.transform(image)
        return tensor, index


def build_records(manifest, split, limit_base_ids=None):
    data = pd.read_csv(manifest)
    if limit_base_ids:
        ids = sorted(data["id"].str.extract(r"(\d+)$")[0].unique())[:limit_base_ids]
        data = data[data["id"].str.extract(r"(\d+)$")[0].isin(ids)].copy()
    records = []
    for row in data.to_dict("records"):
        base_id = str(row["id"]).rsplit("_", 1)[-1]
        label = 0 if row["group"] == "Real" else 1
        for variant, column in (
            ("original", "source"),
            ("jpeg", "jx_path"),
            ("vae_jpeg", "jrx_path"),
        ):
            path = str(row[column])
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            records.append(
                {
                    "id": row["id"],
                    "base_image_id": base_id,
                    "group": row["group"],
                    "label": label,
                    "split": split,
                    "variant": variant,
                    "path": path,
                }
            )
    return records


def load_model(baseline, repos, device):
    if baseline == "univfd":
        repo = repos / "UniversalFakeDetect"
        sys.path.insert(0, str(repo))
        from models import get_model

        model = get_model("CLIP:ViT-L/14")
        checkpoint = repo / "pretrained_weights" / "fc_weights.pth"
        model.fc.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        transform = transforms.Compose(
            [transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)]
        )
        even_dimensions = False
    elif baseline == "npr":
        repo = repos / "NPR"
        sys.path.insert(0, str(repo))
        from networks.resnet import resnet50

        model = resnet50(num_classes=1)
        # NPR.pth is the checkpoint used by the repository's documented test command.
        # It is a training checkpoint whose model keys may carry a DataParallel prefix.
        checkpoint = repo / "NPR.pth"
        state = torch.load(checkpoint, map_location="cpu")["model"]
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        )
        even_dimensions = True
    elif baseline == "rine4":
        repo = repos / "rine"
        # Reuse UnivFD's vendored OpenAI CLIP package when server DNS is unavailable.
        sys.path.insert(0, str(repos / "UniversalFakeDetect" / "models"))
        sys.path.insert(0, str(repo))
        with working_directory(repo):
            from src.utils import get_our_trained_model, get_transforms

            model = get_our_trained_model(ncls=4, device=str(device))
            _, transform, _ = get_transforms()
        checkpoint = repo / "ckpt" / "model_4class_trainable.pth"
        even_dimensions = False
    else:
        raise ValueError(baseline)
    model.to(device).eval()
    return model, transform, even_dimensions, checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=["univfd", "npr", "rine4"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--repos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-base-ids", type=int)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen baseline run")
    device = torch.device(f"cuda:{args.gpu}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    records = build_records(args.manifest, args.split, args.limit_base_ids)
    model, transform, even_dimensions, checkpoint = load_model(args.baseline, args.repos, device)
    dataset = BranchDataset(records, transform, even_dimensions)
    batch_size = 1 if args.baseline == "npr" else args.batch_size
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for tensors, indices in loader:
            tensors = tensors.to(device, non_blocking=True)
            output = model(tensors)
            if isinstance(output, tuple):
                output = output[0]
            logits = output.float().reshape(-1).cpu()
            scores = torch.sigmoid(logits)
            for index, logit, score in zip(indices.tolist(), logits.tolist(), scores.tolist()):
                row = dict(records[index])
                row.update(baseline=args.baseline, logit=logit, fake_score=score)
                rows.append(row)

    fieldnames = list(rows[0])
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "baseline": args.baseline,
        "split": args.split,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "rows": len(rows),
        "unique_images": len(records) // 3,
        "variants": ["original", "jpeg", "vae_jpeg"],
        "device": str(device),
        "batch_size": batch_size,
        "limit_base_ids": args.limit_base_ids,
        "torch": torch.__version__,
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
