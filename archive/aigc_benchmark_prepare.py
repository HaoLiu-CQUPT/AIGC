#!/usr/bin/env python3
"""Remote preparation of the frozen AIGCDetectBenchmark sample."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from unseen_generator_prepare import sha256, write_branches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--vae", type=Path, required=True)
    ap.add_argument("--prior-manifest", type=Path, action="append", default=[])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()
    selection_path = args.root / "selection.csv"
    selected = pd.read_csv(selection_path, dtype=str, keep_default_na=False)
    if selected.duplicated("id").any() or selected.duplicated("zip_path").any():
        raise ValueError("Duplicate selected ID or ZIP path")
    if len(selected) != 1600:
        raise ValueError(f"Unexpected selected image count: {len(selected)}")
    prior_hashes = set()
    prior_manifests = {}
    for manifest in args.prior_manifest:
        prior = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        if "sha256" in prior.columns:
            hashes = {value for value in prior.sha256 if value}
        elif "source" in prior.columns:
            hashes = {sha256(Path(path)) for path in prior.source if Path(path).is_file()}
        else:
            raise ValueError(f"No source hash or source path in {manifest}")
        prior_hashes.update(hashes)
        prior_manifests[str(manifest)] = sha256(manifest)
    rows = []
    for record in selected.to_dict("records"):
        path = args.root / record["relative_path"]
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"Source missing or SHA-256 mismatch: {path}")
        if record["sha256"] in prior_hashes:
            raise ValueError(f"Exact source overlap with previous experiment: {path}")
        with Image.open(path) as image:
            fmt, mode = image.format, image.mode
            raw_width, raw_height = image.size
            orientation = image.getexif().get(274, 1)
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb.load()
            width, height = rgb.size
        if width < 8 or height < 8:
            raise ValueError(f"Image too small for VAE: {path}")
        if raw_width != int(record["width"]) or raw_height != int(record["height"]):
            raise ValueError(f"Unexpected raw image dimensions: {path}")
        row = {
            "id": record["id"],
            "base_image_id": "AIGCBench:" + record["sha256"],
            "content_id": "AIGCBench:" + record["sha256"],
            "group": record["group"], "label": int(record["label"]),
            "generator_family": record["group"], "scope": "benchmark_pilot",
            "sample_id": record["id"], "prompt_id": "",
            "source": str(path), "data_source": "AIGCDetectBenchmark/test_set.zip",
            "zip_path": record["zip_path"],
            "format": fmt, "source_mode": mode,
            "exif_orientation": int(orientation), "width": width, "height": height,
            "bytes": path.stat().st_size, "sha256": record["sha256"],
            "jpeg_path": "", "vae_jpeg_path": "", "vae_seed": "",
            "vae_width": "", "vae_height": "", "vae_crop_left": "", "vae_crop_top": "",
        }
        rows.append(row)
    counts = Counter((row["group"], row["label"]) for row in rows)
    if set(counts.values()) != {100} or len(counts) != 16:
        raise ValueError(f"Unbalanced sample: {counts}")
    duplicates = defaultdict(list)
    for row in rows:
        duplicates[row["sha256"]].append(row["id"])
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"sha256": digest, "ids": "|".join(ids), "count": len(ids)}
         for digest, ids in duplicates.items() if len(ids) > 1]
    ).to_csv(args.output / "duplicate_file_hashes.csv", index=False)
    audit = {
        "selection_sha256": sha256(selection_path),
        "rows": len(rows), "counts": {f"{g}/{y}": n for (g, y), n in sorted(counts.items())},
        "unique_file_hashes": len(duplicates),
        "duplicate_file_hash_groups": sum(len(ids) > 1 for ids in duplicates.values()),
        "all_source_hashes_verified": True,
        "prior_manifest_sha256": prior_manifests,
        "exact_sha256_overlap_with_prior": 0,
    }
    (args.output / "source_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("AUDIT", json.dumps(audit), flush=True)
    write_branches(rows, args.output, args.vae, args.device, args.batch_size)
    print("BRANCH_PREPARATION_COMPLETE", str(args.output), flush=True)


if __name__ == "__main__":
    main()
