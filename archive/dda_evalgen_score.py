#!/usr/bin/env python3
"""Score previously audited EvalGEN branches with a fixed DDA checkpoint.

The frozen branch manifest was audited during the earlier EvalGEN experiment.
This scorer checks that each listed path exists, then records the manifest and
score-file hashes; it does not rehash every image before inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Branches(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.CenterCrop(336), transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.rows[index]["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dda-repo", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", choices=["author", "reproduced"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sys.path.insert(0, str(args.dda_repo))
    from models.dinov2_models_lora import DINOv2ModelWithLoRA

    manifest = pd.read_csv(args.manifest, dtype={"id": str})
    required = {"id", "group", "label", "source", "jpeg_path", "vae_jpeg_path",
                "sha256", "jx_sha256", "jrx_sha256"}
    if required - set(manifest):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(manifest))}")
    rows = []
    for rec in manifest.to_dict("records"):
        for variant, column, hash_column in (
            ("original", "source", "sha256"),
            ("jpeg", "jpeg_path", "jx_sha256"),
            ("vae_jpeg", "vae_jpeg_path", "jrx_sha256"),
        ):
            path = Path(rec[column])
            if not path.is_file():
                raise ValueError(f"Branch missing or modified: {path}")
            rows.append({"id": rec["id"], "group": rec["group"], "label": int(rec["label"]),
                         "variant": variant, "path": str(path)})
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = DINOv2ModelWithLoRA(name="dinov2_vitl14", lora_rank=8, lora_alpha=1, lora_targets=None)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model"], strict=True)
    model.to(device).eval()
    loader = DataLoader(Branches(rows), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    output = []
    with torch.inference_mode():
        for images, indices in loader:
            logits = model(images.to(device, non_blocking=True)).float().reshape(-1).cpu()
            probabilities = torch.sigmoid(logits)
            for index, logit, probability in zip(indices.tolist(), logits.tolist(), probabilities.tolist()):
                output.append({**rows[index], "checkpoint": args.name,
                               "logit": logit, "fake_score": probability})
    if len(output) != len(rows) or not np.isfinite([row["logit"] for row in output]).all():
        raise ValueError("Incomplete or non-finite DDA scores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    metadata = {"checkpoint": args.name, "checkpoint_sha256": sha256(args.checkpoint),
                "manifest_sha256": sha256(args.manifest), "score_sha256": sha256(args.out),
                "images": len(manifest), "branch_scores": len(output), "gpu": args.gpu,
                "batch_size": args.batch_size}
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
