#!/usr/bin/env python3
"""Generate fixed R21+JPEG branches in parallel across several CUDA devices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps
from tqdm import tqdm


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_q80(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=80, subsampling=2, optimize=False, progressive=False)


def _prepare_one_jpeg(args):
    index, row, output = args
    with Image.open(row["source"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        image.load()
    width, height = image.size
    nw, nh = width // 8 * 8, height // 8 * 8
    left, top = (width - nw) // 2, (height - nh) // 2
    ident = row["id"]
    jx = output / "branches/jpeg_q80" / f"{ident}.jpg"
    jrx = output / "branches/vae_jpeg_q80" / f"{ident}.jpg"
    if not jx.is_file():
        save_q80(image, jx)
    return index, {
        "jpeg_path": str(jx), "vae_jpeg_path": str(jrx),
        "vae_seed": hashlib.sha256(ident.encode()).hexdigest()[:8],
        "vae_width": nw, "vae_height": nh,
        "vae_crop_left": left, "vae_crop_top": top,
    }


def _hash_branches(args):
    row, = args
    return sha256(row["jpeg_path"]), sha256(row["vae_jpeg_path"])


def _vae_worker(device_id, jobs, vae_path, batch_size):
    device = torch.device(f"cuda:{device_id}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    vae = AutoencoderKL.from_pretrained(
        vae_path, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    ).to(device).eval()
    total = sum(len(chunk) for _, _, chunk in jobs)
    with torch.inference_mode():
        for width, height, chunk in tqdm(jobs, desc=f"VAE cuda:{device_id} ({total})", position=int(device_id), leave=True):
            for start in range(0, len(chunk), batch_size):
                entries = chunk[start:start + batch_size]
                crops = []
                for row in entries:
                    with Image.open(row["source"]) as im:
                        image = ImageOps.exif_transpose(im).convert("RGB")
                    left, top = int(row["vae_crop_left"]), int(row["vae_crop_top"])
                    crops.append(image.crop((left, top, left + width, top + height)))
                arr = np.stack([np.asarray(crop, dtype=np.uint8) for crop in crops])
                tensor = torch.from_numpy(arr).to(device=device, dtype=torch.float16)
                tensor = (tensor.permute(0, 3, 1, 2) / 255) * 2 - 1
                dist = vae.encode(tensor).latent_dist
                latents = []
                for i, row in enumerate(entries):
                    generator = torch.Generator(device=device).manual_seed(int(row["vae_seed"], 16))
                    noise = torch.randn(dist.mean[i:i + 1].shape, generator=generator,
                                        device=device, dtype=dist.mean.dtype)
                    latents.append(dist.mean[i:i + 1] + dist.std[i:i + 1] * noise)
                scale = getattr(vae.config, "scaling_factor", 0.18215)
                decoded = vae.decode(torch.cat(latents) * scale / scale).sample
                out = (((decoded.float().clamp(-1, 1) + 1) / 2) * 255).round().byte()
                out = out.permute(0, 2, 3, 1).cpu().numpy()
                for pixels, row in zip(out, entries):
                    save_q80(Image.fromarray(pixels, "RGB"), row["vae_jpeg_path"])
                del tensor, dist, latents, decoded, out
    del vae
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--vae", type=Path, required=True)
    ap.add_argument("--devices", default="0,1,2,3,4")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--io-workers", type=int, default=8)
    args = ap.parse_args()
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    manifest_path = args.output / "data_manifest.csv"
    data = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    rows = data.to_dict("records")

    batches = defaultdict(list)
    tasks = [(i, row, args.output) for i, row in enumerate(rows)]
    with ThreadPoolExecutor(max_workers=args.io_workers) as pool:
        for index, fields in tqdm(pool.map(_prepare_one_jpeg, tasks), total=len(tasks), desc="Prepare JPEG branches"):
            rows[index].update(fields)
            batches[(int(fields["vae_width"]), int(fields["vae_height"]))].append(rows[index])

    chunks = []
    for (width, height), records in sorted(batches.items()):
        for start in range(0, len(records), args.batch_size):
            chunks.append((width, height, records[start:start + args.batch_size]))
    assignments = [[] for _ in devices]
    for i, chunk in enumerate(chunks):
        assignments[i % len(devices)].append(chunk)

    ctx = mp.get_context("spawn")
    processes = []
    for device, jobs in zip(devices, assignments):
        if not jobs:
            continue
        proc = ctx.Process(target=_vae_worker, args=(device, jobs, str(args.vae), args.batch_size))
        proc.start()
        processes.append((device, proc))
    failed = []
    for device, proc in processes:
        proc.join()
        if proc.exitcode != 0:
            failed.append((device, proc.exitcode))
    if failed:
        raise RuntimeError(f"VAE workers failed: {failed}")

    with ThreadPoolExecutor(max_workers=args.io_workers) as pool:
        for row, (jx_hash, jrx_hash) in zip(rows, tqdm(pool.map(_hash_branches, [(row,) for row in rows]), total=len(rows), desc="Hash branch outputs")):
            row["jx_sha256"] = jx_hash
            row["jrx_sha256"] = jrx_hash
            row["vae_input_sha256"] = row["sha256"]
            row["original_path"] = row["source"]
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    pd.DataFrame(rows).to_csv(args.output / "branch_manifest.csv", index=False)
    print(f"PARALLEL_VAE_BRANCHES_COMPLETE images={len(rows)} devices={','.join(devices)}", flush=True)


if __name__ == "__main__":
    main()
