#!/usr/bin/env python3
"""Merge deterministic per-device branch score shards and validate coverage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["npr", "univfd", "rine4"], required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    shards = [args.shards_dir / f"{args.baseline}_part{i}.csv" for i in range(args.parts)]
    for path in shards:
        if not path.is_file():
            raise FileNotFoundError(path)
    frames = [pd.read_csv(p, dtype={"id": str, "base_image_id": str, "content_id": str}) for p in shards]
    scores = pd.concat(frames, ignore_index=True)
    expected = pd.read_csv(args.manifest, dtype={"id": str})
    expected_keys = {(ident, variant) for ident in expected.id for variant in ("original", "jpeg", "vae_jpeg")}
    got_keys = list(zip(scores.id, scores.variant))
    if len(got_keys) != len(expected_keys) or len(set(got_keys)) != len(got_keys) or set(got_keys) != expected_keys:
        raise ValueError(f"Shard coverage/uniqueness failure: got={len(got_keys)} expected={len(expected_keys)} unique={len(set(got_keys))}")
    if not np.isfinite(scores.logit.to_numpy(float)).all():
        raise ValueError("Non-finite raw logits in merged score CSV")
    order = {ident: i for i, ident in enumerate(expected.id)}
    variant_order = {"original": 0, "jpeg": 1, "vae_jpeg": 2}
    scores["_image_order"] = scores.id.map(order)
    scores["_variant_order"] = scores.variant.map(variant_order)
    scores = scores.sort_values(["_image_order", "_variant_order"]).drop(columns=["_image_order", "_variant_order"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out, index=False)
    result = {
        "baseline": args.baseline, "images": len(expected), "score_rows": len(scores),
        "expected_branch_rows": len(expected_keys), "coverage_complete": True,
        "all_raw_logits_finite": True, "manifest_sha256": sha256(args.manifest),
        "shard_files": {p.name: sha256(p) for p in shards},
        "merged_csv": str(args.out), "merged_csv_sha256": sha256(args.out),
        "group_counts": {str(k): int(v) for k, v in expected.groupby("group").size().items()},
    }
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
