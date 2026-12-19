#!/usr/bin/env python3
"""Score all three branches in an audited unseen-generator manifest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cross_baseline_score import BranchDataset, load_model, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["npr", "univfd", "rine4"], required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--repos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    data = pd.read_csv(args.manifest, dtype={"id": str, "content_id": str})
    required = {"id", "base_image_id", "content_id", "group", "label", "scope", "source", "jpeg_path", "vae_jpeg_path", "sha256", "jx_sha256", "jrx_sha256"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Manifest columns missing: {sorted(missing)}")
    rows = []
    for row in data.to_dict("records"):
        for variant, column, expected_hash in (
            ("original", "source", "sha256"),
            ("jpeg", "jpeg_path", "jx_sha256"),
            ("vae_jpeg", "vae_jpeg_path", "jrx_sha256"),
        ):
            path = Path(row[column])
            if not path.is_file():
                raise FileNotFoundError(path)
            if sha256(path) != row[expected_hash]:
                raise ValueError(f"Branch changed after manifest freeze: {path}")
            rows.append({
                "id": row["id"], "base_image_id": row["base_image_id"],
                "content_id": row["content_id"], "group": row["group"],
                "label": int(row["label"]), "split": row["scope"],
                "variant": variant, "path": str(path),
            })

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for fixed baseline scoring")
    device = torch.device(f"cuda:{args.gpu}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, transform, even_dimensions, checkpoint = load_model(args.baseline, args.repos, device)
    dataset = BranchDataset(rows, transform, even_dimensions)
    batch_size = 1 if args.baseline == "npr" else args.batch_size
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = []
    with torch.inference_mode():
        for tensors, indices in loader:
            logits = model(tensors.to(device, non_blocking=True))
            if isinstance(logits, tuple):
                logits = logits[0]
            logits = logits.float().reshape(-1).cpu()
            probs = torch.sigmoid(logits)
            for ix, logit, prob in zip(indices.tolist(), logits.tolist(), probs.tolist()):
                output.append({**rows[ix], "baseline": args.baseline, "logit": logit, "fake_score": prob})
    if not output or not np.isfinite([r["logit"] for r in output]).all():
        raise ValueError("No scores or non-finite raw logits")
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    metadata = {
        "baseline": args.baseline, "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest), "score_csv_sha256": sha256(args.out),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "rows": len(output), "images": len(data),
        "variant_counts": data.shape[0] and {"original": len(data), "jpeg": len(data), "vae_jpeg": len(data)},
        "device": str(device), "batch_size": batch_size,
        "torch": torch.__version__, "finite_raw_logits": True,
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
