#!/usr/bin/env python3
"""Deterministic VAE reconstruction, JPEG controls, and image-quality metrics."""
import argparse
import csv
import hashlib
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity


def read_csv(path):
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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reflect_pad(array, multiple):
    height, width = array.shape[:2]
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    mode = "reflect" if height > 1 and width > 1 else "edge"
    padded = np.pad(array, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    return padded, pad_w, pad_h


def image_metrics(a, b):
    x = a.astype(np.float32) / 255.0
    y = b.astype(np.float32) / 255.0
    diff = x - y
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0 else -10.0 * math.log10(mse)
    ssim = float(structural_similarity(x, y, channel_axis=2, data_range=1.0))
    gray_x = x.mean(axis=2)
    gray_y = y.mean(axis=2)
    hf_x = float(np.mean(np.diff(gray_x, axis=0) ** 2) + np.mean(np.diff(gray_x, axis=1) ** 2))
    hf_y = float(np.mean(np.diff(gray_y, axis=0) ** 2) + np.mean(np.diff(gray_y, axis=1) ** 2))
    return {
        "PSNR": psnr,
        "SSIM": ssim,
        "pixel_L1": float(np.mean(np.abs(diff))),
        "pixel_L2": float(np.sqrt(mse)),
        "high_frequency_energy_input": hf_x,
        "high_frequency_energy_output": hf_y,
        "high_frequency_energy_delta": hf_y - hf_x,
    }


class LPIPSMetric:
    def __init__(self, device):
        import lpips
        self.device = device
        self.model = lpips.LPIPS(net="alex").to(device).eval()

    def __call__(self, a, b):
        def tensor(arr):
            value = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
            return value.to(self.device, dtype=torch.float32) / 127.5 - 1.0
        with torch.inference_mode():
            return float(self.model(tensor(a), tensor(b)).flatten()[0].cpu())


def save_png_jpegs(image, png_path, jpeg_dir, sample_id, quality):
    png_path.parent.mkdir(parents=True, exist_ok=True)
    jpeg_dir.mkdir(parents=True, exist_ok=True)
    image.save(png_path, "PNG")
    paths = {}
    for subsampling, label in ((0, "444"), (2, "420")):
        path = jpeg_dir / f"{sample_id}_q{quality}_{label}.jpg"
        image.save(path, "JPEG", quality=quality, subsampling=subsampling, optimize=False, progressive=False)
        paths[label] = path
    return paths


def model_provenance(model, model_id, model_path, revision, dtype):
    config_path = model_path / "config.json"
    weights = sorted(model_path.glob("*.safetensors")) + sorted(model_path.glob("*.bin"))
    return {
        "model_id": model_id,
        "local_path": str(model_path),
        "revision": revision,
        "config_sha256": sha256(config_path),
        "weight_files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in weights],
        "latent_channels": int(model.config.latent_channels),
        "scaling_factor": float(model.config.scaling_factor),
        "block_out_channels": list(model.config.block_out_channels),
        "downsampling_multiple": 2 ** (len(model.config.block_out_channels) - 1),
        "dtype": str(dtype).replace("torch.", ""),
        "diffusers_version": __import__("diffusers").__version__,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--split", choices=("smoke", "main"), required=True)
    parser.add_argument("--reference-name", choices=("SD2.1", "SD3.5", "FLUX.1"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--revision", default="unknown")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--repeat-per-source", type=int, default=100)
    parser.add_argument("--skip-lpips", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(20260923)
    np.random.seed(20260923)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = getattr(torch, args.dtype)
    manifest = read_csv(args.experiment / args.split / "sample_manifest.csv")
    work = args.experiment / args.split / "reconstructions" / args.reference_name
    if work.exists():
        raise FileExistsError(f"refusing to overwrite {work}")
    work.mkdir(parents=True)
    failed_fields = ["stage", "sample_id", "base_id", "source_group", "reference_vae", "error", "traceback"]
    failures = []
    rows = []

    model = AutoencoderKL.from_pretrained(args.model_path, torch_dtype=dtype, use_safetensors=True, local_files_only=True)
    model.to(device).eval()
    provenance = model_provenance(model, args.model_id, args.model_path, args.revision, dtype)
    (work / "model_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    multiple = provenance["downsampling_multiple"]
    lpips_metric = None if args.skip_lpips else LPIPSMetric(device)

    with torch.inference_mode():
        for item in manifest:
            started = time.perf_counter()
            try:
                with Image.open(item["original_path"]) as opened:
                    original_image = ImageOps.exif_transpose(opened).convert("RGB")
                original = np.asarray(original_image).copy()
                padded, pad_right, pad_bottom = reflect_pad(original, multiple)
                x = torch.from_numpy(padded.copy()).permute(2, 0, 1).unsqueeze(0)
                x = x.to(device=device, dtype=dtype) / 127.5 - 1.0
                posterior = model.encode(x).latent_dist
                latent = posterior.mode()
                scaled = latent * float(model.config.scaling_factor)
                decoded = model.decode(scaled / float(model.config.scaling_factor)).sample
                output = ((decoded.float().clamp(-1, 1) + 1.0) * 127.5).round().byte()
                output = output[0, :, : original.shape[0], : original.shape[1]].permute(1, 2, 0).cpu().numpy()
                reconstructed_image = Image.fromarray(output, "RGB")

                identity_png = work / "identity_png" / f"{item['sample_id']}.png"
                identity_jpegs = save_png_jpegs(original_image, identity_png, work / "identity_jpeg", item["sample_id"], args.quality)
                recon_png = work / "reconstructed_png" / f"{item['sample_id']}.png"
                recon_jpegs = save_png_jpegs(reconstructed_image, recon_png, work / "reconstructed_jpeg", item["sample_id"], args.quality)
                metrics = image_metrics(original, output)
                metrics["LPIPS"] = "" if lpips_metric is None else lpips_metric(original, output)
                rows.append({
                    **{k: item[k] for k in ("sample_id", "base_id", "source_group", "original_path")},
                    "reference_vae": args.reference_name,
                    "model_id": args.model_id,
                    "input_width": original.shape[1],
                    "input_height": original.shape[0],
                    "pad_right": pad_right,
                    "pad_bottom": pad_bottom,
                    "padded_width": padded.shape[1],
                    "padded_height": padded.shape[0],
                    "reconstruction_width": output.shape[1],
                    "reconstruction_height": output.shape[0],
                    "identity_png_path": str(identity_png),
                    "jpeg_original_444_path": str(identity_jpegs["444"]),
                    "jpeg_original_420_path": str(identity_jpegs["420"]),
                    "reconstructed_png_path": str(recon_png),
                    "jpeg_reconstructed_444_path": str(recon_jpegs["444"]),
                    "jpeg_reconstructed_420_path": str(recon_jpegs["420"]),
                    "jpeg_quality": args.quality,
                    "runtime_seconds": time.perf_counter() - started,
                    "error": "",
                    **metrics,
                })
            except Exception as exc:
                failures.append({
                    "stage": "first_reconstruction",
                    "sample_id": item["sample_id"],
                    "base_id": item["base_id"],
                    "source_group": item["source_group"],
                    "reference_vae": args.reference_name,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                })
    write_csv(work / "reconstruction_metrics.csv", rows)

    repeat_rows = []
    limits = {}
    if args.split == "main":
        for source in ("Real", "SD2.1", "SD3.5", "FLUX.1"):
            selected = [r["sample_id"] for r in rows if r["source_group"] == source][: args.repeat_per_source]
            limits[source] = set(selected)
    else:
        for source in ("Real", "SD2.1", "SD3.5", "FLUX.1"):
            limits[source] = {r["sample_id"] for r in rows if r["source_group"] == source}
    first_by_id = {r["sample_id"]: r for r in rows}
    with torch.inference_mode():
        for item in manifest:
            if item["sample_id"] not in limits.get(item["source_group"], set()) or item["sample_id"] not in first_by_id:
                continue
            started = time.perf_counter()
            first = first_by_id[item["sample_id"]]
            try:
                with Image.open(first["reconstructed_png_path"]) as opened:
                    r_image = opened.convert("RGB")
                r_array = np.asarray(r_image).copy()
                padded, pad_right, pad_bottom = reflect_pad(r_array, multiple)
                x = torch.from_numpy(padded.copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype) / 127.5 - 1.0
                latent = model.encode(x).latent_dist.mode()
                scaled = latent * float(model.config.scaling_factor)
                decoded = model.decode(scaled / float(model.config.scaling_factor)).sample
                rr = ((decoded.float().clamp(-1, 1) + 1.0) * 127.5).round().byte()
                rr = rr[0, :, : r_array.shape[0], : r_array.shape[1]].permute(1, 2, 0).cpu().numpy()
                rr_path = work / "repeat_png" / f"{item['sample_id']}.png"
                rr_jpegs = save_png_jpegs(Image.fromarray(rr, "RGB"), rr_path, work / "repeat_jpeg", item["sample_id"], args.quality)
                with Image.open(item["original_path"]) as opened:
                    original = np.asarray(ImageOps.exif_transpose(opened).convert("RGB")).copy()
                first_metrics = image_metrics(original, r_array)
                second_metrics = image_metrics(r_array, rr)
                first_lpips = "" if lpips_metric is None else lpips_metric(original, r_array)
                second_lpips = "" if lpips_metric is None else lpips_metric(r_array, rr)
                repeat_rows.append({
                    "sample_id": item["sample_id"], "base_id": item["base_id"], "source_group": item["source_group"],
                    "reference_vae": args.reference_name, "first_reconstruction_path": first["reconstructed_png_path"],
                    "second_reconstruction_path": str(rr_path), "jpeg_second_reconstruction_444_path": str(rr_jpegs["444"]),
                    "jpeg_second_reconstruction_420_path": str(rr_jpegs["420"]),
                    "first_PSNR": first_metrics["PSNR"], "second_PSNR": second_metrics["PSNR"],
                    "first_SSIM": first_metrics["SSIM"], "second_SSIM": second_metrics["SSIM"],
                    "first_LPIPS": first_lpips, "second_LPIPS": second_lpips,
                    "first_pixel_L1": first_metrics["pixel_L1"], "second_pixel_L1": second_metrics["pixel_L1"],
                    "runtime_seconds": time.perf_counter() - started, "error": "",
                })
            except Exception as exc:
                failures.append({
                    "stage": "repeat_reconstruction", "sample_id": item["sample_id"], "base_id": item["base_id"],
                    "source_group": item["source_group"], "reference_vae": args.reference_name,
                    "error": repr(exc), "traceback": traceback.format_exc(),
                })
    write_csv(work / "repeat_reconstruction_metrics.csv", repeat_rows)
    write_csv(work / "failed_samples.csv", failures, failed_fields)
    print(json.dumps({"reference": args.reference_name, "split": args.split, "first_ok": len(rows), "repeat_ok": len(repeat_rows), "failed": len(failures)}, indent=2))


if __name__ == "__main__":
    main()
