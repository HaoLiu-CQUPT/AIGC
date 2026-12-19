#!/usr/bin/env python3
"""Audit EvalGEN/held-out Real inputs and build fixed JPEG/VAE-JPEG branches."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps
from tqdm import tqdm

GENERATORS = {
    "GoT": ("Generative of Things", "strict_unseen"),
    "Infinity": ("Bitwise autoregressive model", "strict_unseen"),
    "NOVA": ("Non-quantized autoregressive model", "strict_unseen"),
    "OmniGen": ("Unified multimodal generation framework", "strict_unseen"),
    "Flux": ("Flux diffusion family; near FLUX.1", "near_seen"),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def canonical_coco_id(value):
    return str(value).rsplit("_", 1)[-1].zfill(12)


def collect_used_real_ids(pilot, confirm, locked):
    used = set()
    for path in (pilot, confirm):
        data = read_csv(path)
        used.update(canonical_coco_id(x) for x in data["id"])
    data = read_csv(locked)
    used.update(canonical_coco_id(x) for x in data["base_image_id"])
    return used


def build_candidates(evalgen_root, real_root, used_real_ids):
    candidates = []
    generator_paths = {}
    for generator, (family, scope) in GENERATORS.items():
        folder = evalgen_root / generator
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing frozen EvalGEN directory: {folder}")
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        generator_paths[generator] = {p.name: p for p in paths}
        for p in paths:
            stem = p.stem
            prompt, sep, replicate = stem.rpartition("_")
            if not sep or not replicate.isdigit():
                raise ValueError(f"Cannot parse frozen EvalGEN filename content ID: {p.name}")
            ident = f"{generator}_{stem}"
            candidates.append({
                "id": ident, "base_image_id": f"{generator}:{prompt}",
                "content_id": f"GenEval:{prompt}", "group": generator, "label": 1,
                "generator_family": family, "scope": scope, "sample_id": replicate,
                "prompt_id": prompt, "source": str(p), "data_source": "EvalGEN/GenEval-JPEG",
            })
    all_names = set().union(*(set(items) for items in generator_paths.values()))
    availability_exclusions = []
    for generator, files in generator_paths.items():
        for missing_name in sorted(all_names - set(files)):
            prompt, _, replicate = Path(missing_name).stem.rpartition("_")
            availability_exclusions.append({
                "generator": generator, "expected_filename": missing_name,
                "prompt_id": prompt, "sample_id": replicate,
                "reason": "file absent from extracted EvalGEN generator directory at frozen inventory",
            })
    for p in sorted(real_root.glob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES or p.stem in used_real_ids:
            continue
        ident = f"Real_{p.stem}"
        candidates.append({
            "id": ident, "base_image_id": f"COCO:{p.stem}",
            "content_id": f"COCO-val2017:{p.stem}", "group": "Real", "label": 0,
            "generator_family": "Real", "scope": "real_control", "sample_id": p.stem,
            "prompt_id": "", "source": str(p), "data_source": "MSCOCO-val2017",
        })
    return candidates, availability_exclusions


def audit_and_manifest(candidates, availability_exclusions, out, dev_manifests, locked_manifest):
    old_hashes = set()
    for manifest in dev_manifests:
        data = read_csv(manifest)
        if "sha256" in data:
            old_hashes.update(v for v in data.sha256 if v)
    locked = read_csv(locked_manifest)
    for path in locked.source:
        if Path(path).is_file():
            old_hashes.add(sha256(path))

    rows, exclusions = [], []
    for rec in tqdm(candidates, desc="Audit source files"):
        p = Path(rec["source"])
        try:
            file_hash = sha256(p)
            if file_hash in old_hashes:
                exclusions.append({**rec, "reason": "exact SHA-256 duplicate of a prior development/locked source"})
                continue
            with Image.open(p) as im:
                image_format = im.format or ""
                source_mode = im.mode
                exif_orientation = im.getexif().get(274, 1)
                image = ImageOps.exif_transpose(im).convert("RGB")
                image.load()
                width, height = image.size
            row = dict(rec)
            row.update({
                "format": image_format, "source_mode": source_mode,
                "exif_orientation": int(exif_orientation), "width": width, "height": height,
                "bytes": p.stat().st_size, "sha256": file_hash,
                "jpeg_path": "", "vae_jpeg_path": "", "vae_seed": "",
                "vae_width": "", "vae_height": "", "vae_crop_left": "", "vae_crop_top": "",
            })
            rows.append(row)
        except Exception as exc:
            exclusions.append({**rec, "reason": f"unreadable/corrupt image: {type(exc).__name__}: {exc}"})

    hashes = defaultdict(list)
    for row in rows:
        hashes[row["sha256"]].append(row["id"])
    duplicate_rows = [
        {"sha256": h, "count": len(ids), "ids": "|".join(ids)}
        for h, ids in hashes.items() if len(ids) > 1
    ]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "data_manifest.csv", index=False)
    pd.DataFrame(exclusions, columns=list(candidates[0]) + ["reason"]).to_csv(out / "exclusions.csv", index=False)
    pd.DataFrame(availability_exclusions, columns=["generator", "expected_filename", "prompt_id", "sample_id", "reason"]).to_csv(
        out / "availability_exclusions.csv", index=False
    )
    pd.DataFrame(duplicate_rows, columns=["sha256", "count", "ids"]).to_csv(out / "duplicate_file_hashes.csv", index=False)

    counts = Counter(row["group"] for row in rows)
    summary = {
        "records": len(rows), "group_counts": dict(counts),
        "exclusions": len(exclusions), "duplicate_hash_groups": len(duplicate_rows),
        "expected_but_missing_files": availability_exclusions,
        "pilot_manifest_sha256": sha256(dev_manifests[0]),
        "confirm_manifest_sha256": sha256(dev_manifests[1]),
        "locked_manifest_sha256": sha256(locked_manifest),
        "sha256_overlap_with_development_or_locked": 0,
        "scope": "generator_family and content-group rules frozen in UNSEEN_GENERATOR_PROTOCOL.md",
    }
    (out / "source_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows, summary


def make_jpeg(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=80, subsampling=2, optimize=False, progressive=False)


def write_branches(rows, out, vae_path, device, batch_size):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VAE reconstruction")
    device = torch.device(device)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    vae = AutoencoderKL.from_pretrained(
        vae_path, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    ).to(device).eval()
    if not rows:
        raise RuntimeError("No valid images remain after source audit")

    batches = defaultdict(list)
    for row in rows:
        with Image.open(row["source"]) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        width, height = image.size
        nw, nh = (width // 8) * 8, (height // 8) * 8
        left, top = (width - nw) // 2, (height - nh) // 2
        crop = image.crop((left, top, left + nw, top + nh))
        jx_path = out / "branches" / "jpeg_q80" / f"{row['id']}.jpg"
        jr_path = out / "branches" / "vae_jpeg_q80" / f"{row['id']}.jpg"
        make_jpeg(image, jx_path)
        row["jpeg_path"] = str(jx_path)
        row["vae_jpeg_path"] = str(jr_path)
        row["vae_seed"] = hashlib.sha256(row["id"].encode()).hexdigest()[:8]
        row["vae_width"], row["vae_height"] = nw, nh
        row["vae_crop_left"], row["vae_crop_top"] = left, top
        batches[(nw, nh)].append((row, str(jr_path)))

    for (width, height), items in tqdm(sorted(batches.items()), desc="VAE dimension batches"):
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            crops = []
            for row, _ in chunk:
                with Image.open(row["source"]) as im:
                    image = ImageOps.exif_transpose(im).convert("RGB")
                left, top = int(row["vae_crop_left"]), int(row["vae_crop_top"])
                width, height = int(row["vae_width"]), int(row["vae_height"])
                crops.append(image.crop((left, top, left + width, top + height)))
            np_batch = np.stack([np.asarray(crop, dtype=np.uint8) for crop in crops])
            tensor = torch.from_numpy(np_batch).to(device=device, dtype=torch.float16)
            tensor = (tensor.permute(0, 3, 1, 2) / 255) * 2 - 1
            with torch.inference_mode():
                dist = vae.encode(tensor).latent_dist
                latents = []
                for i, (row, _) in enumerate(chunk):
                    seed = int(row["vae_seed"], 16)
                    generator = torch.Generator(device=device).manual_seed(seed)
                    noise = torch.randn(
                        dist.mean[i:i + 1].shape, generator=generator,
                        device=device, dtype=dist.mean.dtype,
                    )
                    latents.append(dist.mean[i:i + 1] + dist.std[i:i + 1] * noise)
                latent_batch = torch.cat(latents) * getattr(vae.config, "scaling_factor", 0.18215)
                decoded = vae.decode(latent_batch / getattr(vae.config, "scaling_factor", 0.18215)).sample
                arr = (((decoded.float().clamp(-1, 1) + 1) / 2) * 255).round().byte()
                arr = arr.permute(0, 2, 3, 1).cpu().numpy()
            for image_array, (_, jr_path) in zip(arr, chunk):
                make_jpeg(Image.fromarray(image_array, "RGB"), jr_path)
            del tensor, dist, latent_batch, decoded, arr
    del vae
    torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / "data_manifest.csv", index=False)
    branch_rows = []
    for row in rows:
        branch_rows.append({
            **row, "original_path": row["source"],
            "jx_sha256": sha256(row["jpeg_path"]),
            "jrx_sha256": sha256(row["vae_jpeg_path"]),
            "vae_input_sha256": row["sha256"],
        })
    pd.DataFrame(branch_rows).to_csv(out / "branch_manifest.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--evalgen-root", type=Path, required=True)
    ap.add_argument("--real-root", type=Path, required=True)
    ap.add_argument("--pilot-manifest", type=Path, required=True)
    ap.add_argument("--confirm-manifest", type=Path, required=True)
    ap.add_argument("--locked-manifest", type=Path, required=True)
    ap.add_argument("--vae", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="prepare one fixed-order sample per fake family plus one held-out Real")
    args = ap.parse_args()

    used_ids = collect_used_real_ids(args.pilot_manifest, args.confirm_manifest, args.locked_manifest)
    candidates, availability_exclusions = build_candidates(args.evalgen_root, args.real_root, used_ids)
    if args.smoke:
        smoke_rows = []
        for group in list(GENERATORS) + ["Real"]:
            smoke_rows.append(next(row for row in candidates if row["group"] == group))
        candidates = smoke_rows
    rows, summary = audit_and_manifest(
        candidates, availability_exclusions, args.output,
        [args.pilot_manifest, args.confirm_manifest], args.locked_manifest,
    )
    print("SOURCE_AUDIT", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    write_branches(rows, args.output, args.vae, args.device, args.batch_size)
    print("BRANCH_PREPARATION_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
