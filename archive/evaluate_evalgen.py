#!/usr/bin/env python3
"""Evaluate the official DDA checkpoint on EvalGEN."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from evaluate_dda_coco import evaluate_directory
from models.dinov2_models_lora import DINOv2ModelWithLoRA


GENERATORS = {
    "Flux": "diffusion",
    "GoT": "diffusion",
    "Infinity": "autoregressive",
    "NOVA": "autoregressive",
    "OmniGen": "diffusion",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std_population": float(array.std(ddof=0)),
        "std_sample": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def save_results(args: argparse.Namespace, rows: list[dict]) -> tuple[Path, Path]:
    """Persist every completed generator so an interrupted run can resume."""
    all_values = [row["accuracy"] for row in rows]
    diffusion_values = [
        row["accuracy"] for row in rows if row["architecture"] == "diffusion"
    ]
    autoregressive_values = [
        row["accuracy"]
        for row in rows
        if row["architecture"] == "autoregressive"
    ]
    summary = {
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "device": str(args.device),
        "threshold": 0.5,
        "input_size": 336,
        "completed_generators": len(rows),
        "all_generators": stats(all_values) if all_values else None,
        "diffusion": stats(diffusion_values) if diffusion_values else None,
        "autoregressive": (
            stats(autoregressive_values) if autoregressive_values else None
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "evalgen_results.csv"
    json_path = args.output_dir / "evalgen_results.json"
    fieldnames = [
        "generator",
        "architecture",
        "images",
        "correct",
        "accuracy",
        "mean_fake_score",
        "std_fake_score",
        "directory",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "generators": rows}, handle, indent=2)
    return csv_path, json_path


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    transform = transforms.Compose(
        [
            transforms.CenterCrop(336),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )

    print(f"Loading checkpoint: {args.checkpoint}")
    model = DINOv2ModelWithLoRA(
        name="dinov2_vitl14", lora_rank=8, lora_alpha=1, lora_targets=None
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "evalgen_results.csv"
    rows = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["images"] = int(row["images"])
                row["correct"] = int(row["correct"])
                row["accuracy"] = float(row["accuracy"])
                row["mean_fake_score"] = float(row["mean_fake_score"])
                row["std_fake_score"] = float(row["std_fake_score"])
                rows.append(row)
        print(f"Resuming with {len(rows)} completed generator(s): "
              f"{[row['generator'] for row in rows]}")

    completed = {row["generator"] for row in rows}
    for generator, architecture in GENERATORS.items():
        if generator in completed:
            print(f"{generator}: already completed, skipping")
            continue
        directory = args.data_root / generator
        result = evaluate_directory(
            model,
            directory,
            target=1,
            transform=transform,
            device=device,
            batch_size=args.batch_size,
            workers=args.workers,
            description=generator,
        )
        result["generator"] = generator
        result["architecture"] = architecture
        rows.append(result)
        print(f"{generator}: {result['accuracy'] * 100:.2f}%")
        save_results(args, rows)

    csv_path, json_path = save_results(args, rows)
    with json_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)["summary"]
    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
