#!/usr/bin/env python3
"""Reproduce two real/fake C_full prediction traces from frozen benchmark files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from aigc_benchmark_cfull_audit import FEATURES, build_features, digest


def score_trace(row: pd.Series, spec: dict) -> dict:
    columns = spec["features"]
    x = row[columns].to_numpy(float)
    mean = np.asarray(spec["scaler_mean"], dtype=float)
    scale = np.asarray(spec["scaler_scale"], dtype=float)
    weights = np.asarray(spec["coefficients_standardized"], dtype=float)
    standardized = (x - mean) / scale
    contributions = standardized * weights
    linear_score = float(spec["intercept"] + contributions.sum())
    probability = float(expit(linear_score))
    return {
        "features": {
            name: {
                "raw": float(value), "training_mean": float(m), "training_scale": float(s),
                "standardized": float(z), "weight": float(w), "linear_contribution": float(c),
            }
            for name, value, m, s, z, w, c in zip(
                columns, x, mean, scale, standardized, weights, contributions
            )
        },
        "intercept": float(spec["intercept"]),
        "linear_score": linear_score,
        "fused_fake_score": probability,
        "threshold": float(spec["threshold"]),
        "predicted_label": int(probability >= spec["threshold"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["author", "reproduced"], default="author")
    parser.add_argument("--real-id", default="biggan_0_0000")
    parser.add_argument("--fake-id", default="biggan_1_0000")
    args = parser.parse_args()
    root = args.root.resolve()
    selection = pd.read_csv(root / "selection.csv", dtype={"id": str})
    score_path = root / "scores" / f"dda_{args.checkpoint}.csv"
    raw = pd.read_csv(score_path, dtype={"id": str})
    prior = json.loads((root / "dda_pilot_evaluation.json").read_text(encoding="utf-8"))
    if digest(score_path) != prior["checkpoints"][args.checkpoint]["scores_sha256"]:
        raise ValueError("Score file has changed")
    frame = build_features(selection, raw).set_index("id")
    specs = {}
    for name, features in (("A_sx", ["s_x"]), ("C_full", FEATURES)):
        path = root / "dda_models" / f"{args.checkpoint}__main__{name}.json"
        if digest(path) != prior["checkpoints"][args.checkpoint]["model_json_sha256"][name]:
            raise ValueError("Frozen model metadata has changed")
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec["features"] != features:
            raise ValueError("Unexpected feature order")
        specs[name] = spec
    output = {"checkpoint": args.checkpoint, "score_sha256": digest(score_path), "examples": {}}
    for expected_label, ident in ((0, args.real_id), (1, args.fake_id)):
        if ident not in frame.index:
            raise ValueError(f"Unknown sample ID: {ident}")
        row = frame.loc[ident]
        if int(row.label) != expected_label:
            raise ValueError(f"Unexpected label for {ident}")
        selected = selection.set_index("id").loc[ident]
        branch = raw[raw.id == ident].set_index("variant")
        output["examples"][ident] = {
            "label": int(row.label), "group": row.group,
            "source_relative_path": selected.relative_path,
            "source_sha256": selected.sha256,
            "image_width": int(selected.width), "image_height": int(selected.height),
            "branch_logits": {key: float(branch.loc[key, "logit"]) for key in ("original", "jpeg", "vae_jpeg")},
            "branch_fake_scores": {
                key: float(branch.loc[key, "fake_score"]) for key in ("original", "jpeg", "vae_jpeg")
            },
            "raw_DDA_0p5_predicted_label": int(row.s_x >= .5),
            "A_sx": score_trace(row, specs["A_sx"]),
            "C_full": score_trace(row, specs["C_full"]),
        }
    path = root / f"trace_examples_{args.checkpoint}.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(path)
    for ident, example in output["examples"].items():
        print(ident, "label", example["label"])
        print("scores", example["branch_fake_scores"])
        for name in ("A_sx", "C_full"):
            trace = example[name]
            print(name, "linear", round(trace["linear_score"], 6),
                  "score", round(trace["fused_fake_score"], 6),
                  "threshold", round(trace["threshold"], 6),
                  "prediction", trace["predicted_label"])
            print({key: round(value["linear_contribution"], 6)
                   for key, value in trace["features"].items()})


if __name__ == "__main__":
    main()
