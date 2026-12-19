#!/usr/bin/env python3
"""Apply frozen DDA A_sx/C_full models to the classic benchmark pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from aigc_benchmark_evaluate import bootstrap_delta, digest, metrics

CHECKPOINTS = ("author", "reproduced")


def predict(frame: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    features = frame[spec["features"]].to_numpy(float)
    mean = np.asarray(spec["scaler_mean"], dtype=float)
    scale = np.asarray(spec["scaler_scale"], dtype=float)
    weights = np.asarray(spec["coefficients_standardized"], dtype=float)
    probability = expit(((features - mean) / scale) @ weights + float(spec["intercept"]))
    return probability, probability >= float(spec["threshold"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    root = args.root.resolve()
    selection = pd.read_csv(root / "selection.csv", dtype={"id": str})
    expected = selection[["id", "group", "label", "sha256"]].copy()
    output = {"pilot": True, "sample_per_group_and_class": 100,
              "selection_sha256": digest(root / "selection.csv"),
              "checkpoints": {}}
    for checkpoint in CHECKPOINTS:
        score_path = root / "scores" / f"dda_{checkpoint}.csv"
        raw = pd.read_csv(score_path, dtype={"id": str})
        if len(raw) != 4800 or raw.duplicated(["id", "variant"]).any():
            raise ValueError(f"Incomplete DDA branch scores for {checkpoint}")
        if set(raw.id) != set(expected.id) or set(raw.variant) != {"original", "jpeg", "vae_jpeg"}:
            raise ValueError(f"Score IDs or variants differ for {checkpoint}")
        observed = raw.drop_duplicates("id")[["id", "group", "label"]].copy()
        observed["label"] = observed.label.astype(int)
        if not observed.sort_values("id").reset_index(drop=True).equals(
            expected[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
        ):
            raise ValueError(f"Score labels differ for {checkpoint}")
        wide = raw.pivot(index="id", columns="variant", values="fake_score").reset_index()
        wide = expected.merge(wide, on="id", validate="one_to_one")
        wide["s_x"] = wide.original.astype(float)
        wide["s_jx"] = wide.jpeg.astype(float)
        wide["s_jrx"] = wide.vae_jpeg.astype(float)
        wide["delta_jpeg"] = wide.s_jx - wide.s_x
        wide["delta_vae_matched"] = wide.s_jrx - wide.s_jx
        wide["relative_position"] = (wide.s_x - wide.s_jx) / (wide.s_jrx - wide.s_jx + 1e-8)
        wide["dual_order"] = ((wide.s_jx < wide.s_x) & (wide.s_x < wide.s_jrx)).astype(int)
        wide["min_margin"] = np.minimum(wide.s_x - wide.s_jx, wide.s_jrx - wide.s_x)
        if not np.isfinite(wide[["s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "min_margin"]].to_numpy()).all():
            raise ValueError("Non-finite DDA features")
        model_hashes = {}
        for model, target in (("A_sx", "A0"), ("C_full", "A3")):
            model_path = args.models / f"{checkpoint}__main__{model}.json"
            spec = json.loads(model_path.read_text(encoding="utf-8"))
            wide["A0_original" if target == "A0" else "A3_full"], wide["A0_pred" if target == "A0" else "A3_pred"] = predict(wide, spec)
            model_hashes[model] = digest(model_path)
        groups = {}
        for group in expected.group.unique():
            sub = wide[wide.group == group].reset_index(drop=True)
            y = sub.label.to_numpy(int)
            raw_metrics = metrics(y, sub.s_x.to_numpy(float), (sub.s_x >= .5).to_numpy(bool))
            a = metrics(y, sub.A0_original.to_numpy(float), sub.A0_pred.to_numpy(bool))
            c = metrics(y, sub.A3_full.to_numpy(float), sub.A3_pred.to_numpy(bool))
            groups[group] = {
                "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                "raw_DDA_0p5": raw_metrics, "A_sx": a, "C_full": c,
                "C_minus_A_auc": c["auc"] - a["auc"],
                "C_minus_A_balanced_accuracy": c["balanced_accuracy"] - a["balanced_accuracy"],
                **bootstrap_delta(sub, args.bootstrap),
            }
        others = [v for k, v in groups.items() if k != "progan"]
        output["checkpoints"][checkpoint] = {
            "scores_sha256": digest(score_path), "model_json_sha256": model_hashes,
            "groups": groups,
            "non_progan_equal_group_macro": {
                "A_sx_auc": float(np.mean([v["A_sx"]["auc"] for v in others])),
                "C_full_auc": float(np.mean([v["C_full"]["auc"] for v in others])),
                "C_minus_A_auc": float(np.mean([v["C_minus_A_auc"] for v in others])),
                "C_minus_A_balanced_accuracy": float(np.mean([v["C_minus_A_balanced_accuracy"] for v in others])),
            },
        }
    path = root / "dda_pilot_evaluation.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v["non_progan_equal_group_macro"] for k, v in output["checkpoints"].items()}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
