#!/usr/bin/env python3
"""Prepare immutable smoke/main manifests and provenance for the VAE matrix."""
import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps


LOCKED = Path("/srv/aigc/DDA_data/eval/results/dual_reference_separability_20260923/locked_test_manifest.csv")
PILOT = Path("/srv/aigc/DDA_data/eval/results/dual_reference_20260922/pilot/manifest.csv")
CONFIRM = Path("/srv/aigc/DDA_data/eval/results/dual_reference_20260922/confirm/manifest.csv")
SOURCE_ORDER = ("Real", "SD2.1", "SD3.5", "FLUX.1")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prior_keys(path):
    if not path.exists():
        return set(), set()
    rows = read_csv(path)
    paths = {r.get("source", r.get("original_path", "")) for r in rows}
    bases = set()
    for row in rows:
        value = row.get("base_image_id", row.get("base_id", ""))
        if value:
            bases.add(str(int(float(value))))
        elif row.get("source"):
            bases.add(str(int(Path(row["source"]).stem)))
    return paths, bases


def git_output(args):
    return subprocess.check_output(args, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-base-ids", type=int, default=5)
    parser.add_argument("--main-base-ids", type=int, default=500)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected = [out / "config.json", out / "smoke" / "sample_manifest.csv", out / "main" / "sample_manifest.csv"]
    if any(path.exists() for path in protected):
        raise FileExistsError(f"refusing to overwrite an initialized experiment directory: {out}")

    locked = read_csv(LOCKED)
    by_base = {}
    base_order = []
    for row in locked:
        base = str(int(float(row["base_image_id"])))
        if base not in by_base:
            by_base[base] = {}
            base_order.append(base)
        by_base[base][row["group"]] = row
    complete = [base for base in base_order if set(by_base[base]) == set(SOURCE_ORDER)]
    needed = args.smoke_base_ids + args.main_base_ids
    if len(complete) < needed:
        raise RuntimeError(f"only {len(complete)} complete locked IDs; need {needed}")

    pilot_paths, pilot_bases = prior_keys(PILOT)
    confirm_paths, confirm_bases = prior_keys(CONFIRM)
    selections = {
        "smoke": complete[: args.smoke_base_ids],
        "main": complete[args.smoke_base_ids : needed],
    }
    all_rows = []
    for split, bases in selections.items():
        rows = []
        for base in bases:
            for group in SOURCE_ORDER:
                old = by_base[base][group]
                path = Path(old["source"])
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image)
                    fmt = image.format or path.suffix.lstrip(".").upper()
                    width, height = image.size
                in_pilot = str(path) in pilot_paths or base in pilot_bases
                in_confirm = str(path) in confirm_paths or base in confirm_bases
                row = {
                    "sample_id": old["id"],
                    "base_id": base,
                    "source_group": group,
                    "original_path": str(path),
                    "file_format": fmt,
                    "width": width,
                    "height": height,
                    "file_size": path.stat().st_size,
                    "sha256": sha256(path),
                    "prior_pilot": int(in_pilot),
                    "prior_main_confirm": int(in_confirm),
                    "prior_locked": 1,
                    "experiment_split": split,
                }
                rows.append(row)
                all_rows.append(row)
        write_csv(out / split / "sample_manifest.csv", rows)

    overlap = set(selections["smoke"]) & set(selections["main"])
    if overlap:
        raise AssertionError(f"smoke/main overlap: {sorted(overlap)[:5]}")
    if any(r["prior_pilot"] or r["prior_main_confirm"] for r in all_rows):
        raise AssertionError("locked manifest unexpectedly overlaps prior pilot/confirm")

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_locked_manifest": str(LOCKED),
        "source_locked_manifest_sha256": sha256(LOCKED),
        "smoke_base_ids": selections["smoke"],
        "main_base_ids": selections["main"],
        "source_order": SOURCE_ORDER,
        "jpeg": {
            "quality": 80,
            "main_subsampling": 0,
            "sensitivity_subsampling": 2,
            "optimize": False,
            "progressive": False,
        },
        "reconstruction": {
            "color": "RGB",
            "resize": None,
            "padding": "reflect right/bottom to model downsampling multiple; crop back",
            "posterior": "mode",
            "output": "lossless PNG",
            "seed": 20260923,
            "deterministic_algorithms": True,
        },
        "checkpoints": {
            "reproduced": "/home/researcher/av_deepfake/DDA/outputs/dda_full_reproduction_20260918_203615/model_epoch_0.pth",
            "author": "/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth",
        },
        "models": {
            "SD2.1": {
                "model_id": "sd2-community/stable-diffusion-2-1",
                "subfolder": "vae",
                "local_path": "/srv/aigc/DDA_data/eval/results/dual_reference_20260922/vae_sd21",
                "status": "available; nominal same-family only",
            },
            "SD3.5": {
                "model_id": "stabilityai/stable-diffusion-3.5-large",
                "subfolder": "vae",
                "expected_revision": "ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f",
                "status": "blocked: gated official repository; no authenticated access",
            },
            "FLUX.1": {
                "model_id": "black-forest-labs/FLUX.1-dev",
                "subfolder": "vae",
                "expected_revision": "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21",
                "status": "blocked: gated official repository; no authenticated access",
            },
        },
    }
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    repo = Path("/home/researcher/av_deepfake/DDA/Dual-Data-Alignment")
    (out / "git_commit.txt").write_text(git_output(["git", "-C", str(repo), "rev-parse", "HEAD"]) + "\n", encoding="utf-8")
    (out / "commands.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n# Commands are appended as stages are run.\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "smoke_rows": args.smoke_base_ids * 4, "main_rows": args.main_base_ids * 4, "complete_locked_ids": len(complete)}, indent=2))


if __name__ == "__main__":
    main()
