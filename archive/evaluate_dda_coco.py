#!/usr/bin/env python3
"""Evaluate the official DDA checkpoint on the DDA-COCO benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from models.dinov2_models_lora import DINOv2ModelWithLoRA


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SUBSET_ALIASES = {
    "sdxl-vae": "XL",
    "sd-vae-ft-ema": "EMA",
    "sd-vae-ft-mse": "MSE",
    "stable-diffusion-2-1": "SD21",
    "stable-diffusion-3.5-large": "SD35",
    "FLUX.1": "FLUX.1",
}


class ImagePathDataset(Dataset):
    def __init__(self, paths: Iterable[Path], transform: transforms.Compose):
        self.paths = sorted(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, str(path)


def image_paths(directory: Path) -> list[Path]:
    return [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]


def evaluate_directory(
    model: torch.nn.Module,
    directory: Path,
    target: int,
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int,
    workers: int,
    description: str,
) -> dict:
    paths = image_paths(directory)
    if not paths:
        raise RuntimeError(f"No images found under {directory}")

    loader = DataLoader(
        ImagePathDataset(paths, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )

    correct = 0
    score_sum = 0.0
    score_sq_sum = 0.0
    total = 0
    with torch.inference_mode():
        for images, _ in tqdm(loader, desc=description, unit="batch"):
            images = images.to(device, non_blocking=True)
            scores = model(images).sigmoid().flatten()
            predictions = scores >= 0.5
            if target == 1:
                correct += int(predictions.sum().item())
            else:
                correct += int((~predictions).sum().item())
            score_sum += float(scores.sum().item())
            score_sq_sum += float((scores * scores).sum().item())
            total += scores.numel()

    mean_score = score_sum / total
    score_variance = max(0.0, score_sq_sum / total - mean_score * mean_score)
    return {
        "directory": str(directory),
        "target": target,
        "images": total,
        "correct": correct,
        "accuracy": correct / total,
        "mean_fake_score": mean_score,
        "std_fake_score": score_variance**0.5,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--real-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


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

    rows = []
    real_result = None
    if args.real_dir is not None:
        real_result = evaluate_directory(
            model,
            args.real_dir,
            target=0,
            transform=transform,
            device=device,
            batch_size=args.batch_size,
            workers=args.workers,
            description="Real",
        )
        real_result["subset"] = "Real"
        real_result["balanced_accuracy"] = None
        rows.append(real_result)
        print(f"Real accuracy: {real_result['accuracy'] * 100:.2f}%")

    subset_dirs = sorted(
        (path for path in args.data_root.iterdir() if path.is_dir()),
        key=lambda path: list(SUBSET_ALIASES).index(path.name)
        if path.name in SUBSET_ALIASES
        else len(SUBSET_ALIASES),
    )
    for subset_dir in subset_dirs:
        image_dir = subset_dir / "val2017"
        if not image_dir.is_dir():
            image_dir = subset_dir
        result = evaluate_directory(
            model,
            image_dir,
            target=1,
            transform=transform,
            device=device,
            batch_size=args.batch_size,
            workers=args.workers,
            description=SUBSET_ALIASES.get(subset_dir.name, subset_dir.name),
        )
        result["subset"] = SUBSET_ALIASES.get(subset_dir.name, subset_dir.name)
        result["balanced_accuracy"] = (
            (real_result["accuracy"] + result["accuracy"]) / 2
            if real_result is not None
            else None
        )
        rows.append(result)
        message = f"{result['subset']} fake accuracy: {result['accuracy'] * 100:.2f}%"
        if result["balanced_accuracy"] is not None:
            message += f", balanced: {result['balanced_accuracy'] * 100:.2f}%"
        print(message)

    fake_rows = [row for row in rows if row["target"] == 1]
    fake_accuracies = np.array([row["accuracy"] for row in fake_rows])
    balanced_accuracies = np.array(
        [row["balanced_accuracy"] for row in fake_rows if row["balanced_accuracy"] is not None]
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "real_dir": str(args.real_dir) if args.real_dir else None,
        "device": str(device),
        "threshold": 0.5,
        "input_size": 336,
        "fake_accuracy_mean": float(fake_accuracies.mean()),
        "fake_accuracy_std_population": float(fake_accuracies.std(ddof=0)),
        "fake_accuracy_std_sample": float(fake_accuracies.std(ddof=1)),
    }
    if balanced_accuracies.size:
        summary.update(
            {
                "balanced_accuracy_mean": float(balanced_accuracies.mean()),
                "balanced_accuracy_std_population": float(
                    balanced_accuracies.std(ddof=0)
                ),
                "balanced_accuracy_std_sample": float(
                    balanced_accuracies.std(ddof=1)
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "dda_coco_results.csv"
    json_path = args.output_dir / "dda_coco_results.json"
    fieldnames = [
        "subset",
        "target",
        "images",
        "correct",
        "accuracy",
        "balanced_accuracy",
        "mean_fake_score",
        "std_fake_score",
        "directory",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "subsets": rows}, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
