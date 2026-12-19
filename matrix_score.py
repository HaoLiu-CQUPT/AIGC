#!/usr/bin/env python3
"""Score every matrix branch with the exact established DDA preprocessing."""
import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


INFERENCE = Path("/home/researcher/av_deepfake/DDA/Dual-Data-Alignment/Inference")
DINOV2_CACHE = Path("/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main")
CHECKPOINTS = {
    "reproduced": Path("/home/researcher/av_deepfake/DDA/outputs/dda_full_reproduction_20260918_203615/model_epoch_0.pth"),
    "author": Path("/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth"),
}
TRANSFORM = transforms.Compose([
    transforms.CenterCrop(336),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
    ),
])


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


class Images(Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row = self.entries[index]
        with Image.open(row["path"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            value = TRANSFORM(image)
        return value, index


def install_cached_hub():
    original = torch.hub.load

    def cached(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2":
            return original(str(DINOV2_CACHE), model, *args, source="local", **kwargs)
        return original(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = cached


def build_entries(experiment, split, references):
    entries = []
    for reference in references:
        work = experiment / split / "reconstructions" / reference
        first = read_csv(work / "reconstruction_metrics.csv")
        repeat = {r["sample_id"]: r for r in read_csv(work / "repeat_reconstruction_metrics.csv")}
        for row in first:
            common = {
                "sample_id": row["sample_id"], "base_id": row["base_id"], "source_group": row["source_group"],
                "reference_vae": reference,
            }
            variants = {
                "original": row["original_path"],
                "identity_png": row["identity_png_path"],
                "jpeg_original_444": row["jpeg_original_444_path"],
                "jpeg_original_420": row["jpeg_original_420_path"],
                "reconstructed": row["reconstructed_png_path"],
                "jpeg_reconstructed_444": row["jpeg_reconstructed_444_path"],
                "jpeg_reconstructed_420": row["jpeg_reconstructed_420_path"],
            }
            if row["sample_id"] in repeat:
                rr = repeat[row["sample_id"]]
                variants.update({
                    "repeat_reconstructed": rr["second_reconstruction_path"],
                    "jpeg_repeat_reconstructed_444": rr["jpeg_second_reconstruction_444_path"],
                    "jpeg_repeat_reconstructed_420": rr["jpeg_second_reconstruction_420_path"],
                })
            for variant, path in variants.items():
                entries.append({**common, "variant": variant, "path": path})
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--split", choices=("smoke", "main"), required=True)
    parser.add_argument("--references", nargs="+", default=["SD2.1", "SD3.5", "FLUX.1"])
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    entries = build_entries(args.experiment, args.split, args.references)
    if not entries:
        raise RuntimeError("no reconstruction entries found")
    loader = DataLoader(
        Images(entries), batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
    )
    torch.cuda.set_device(args.device)
    install_cached_hub()
    sys.path.insert(0, str(INFERENCE))
    from models.dinov2_models_lora import DINOv2ModelWithLoRA

    score_rows = []
    failures = []
    for checkpoint, path in CHECKPOINTS.items():
        try:
            model = DINOv2ModelWithLoRA(name="dinov2_vitl14", lora_rank=8, lora_alpha=1, lora_targets=None)
            state = torch.load(path, map_location="cpu")
            model.load_state_dict(state["model"], strict=True)
            model.to(args.device).eval()
            offset = 0
            with torch.inference_mode():
                for images, indices in tqdm(loader, desc=checkpoint):
                    logits = model(images.to(args.device, non_blocking=True)).flatten().float().cpu()
                    scores = logits.sigmoid()
                    for index, logit, score in zip(indices.tolist(), logits.tolist(), scores.tolist()):
                        item = entries[index]
                        score_rows.append({
                            "sample_id": item["sample_id"], "base_id": item["base_id"],
                            "source_group": item["source_group"], "reference_vae": item["reference_vae"],
                            "checkpoint": checkpoint, "variant": item["variant"], "path": item["path"],
                            "logit": logit, "fake_score": score, "prediction": int(score >= 0.5), "error": "",
                        })
                    offset += len(indices)
            del model, state
            torch.cuda.empty_cache()
        except Exception as exc:
            failures.append({"stage": "DDA_score", "checkpoint": checkpoint, "error": repr(exc), "traceback": traceback.format_exc()})
    out = args.experiment / args.split
    write_csv(out / "per_image_scores.csv", score_rows)
    write_csv(out / "score_failures.csv", failures, ["stage", "checkpoint", "error", "traceback"])
    (out / "score_config.json").write_text(json.dumps({
        "device": args.device, "batch_size": args.batch_size, "workers": args.workers,
        "preprocessing": "CenterCrop(336), ToTensor, CLIP mean/std; exact established DDA flow",
        "checkpoints": {k: str(v) for k, v in CHECKPOINTS.items()},
    }, indent=2), encoding="utf-8")
    print(json.dumps({"entries_per_checkpoint": len(entries), "score_rows": len(score_rows), "failures": len(failures)}, indent=2))


if __name__ == "__main__":
    main()
