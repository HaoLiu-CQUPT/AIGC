#!/usr/bin/env python3
"""Evaluate frozen A0/A3 fusion models on AIGCDetectBenchmark pilot scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

BASELINES = ("npr", "univfd", "rine4")
METHODS = ("A0_original", "A1_jpeg", "A2_vae", "A3_full", "B_response")
SEED = 20261010


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_predict(frame: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    values = frame[spec["features"]].to_numpy(float)
    mean = np.asarray(spec["standard_scaler_mean"], dtype=float)
    scale = np.asarray(spec["standard_scaler_scale"], dtype=float)
    weights = np.asarray(spec["coefficient"], dtype=float)
    probability = expit(((values - mean) / scale) @ weights + float(spec["intercept"]))
    return probability, probability >= float(spec["threshold"])


def metrics(y: np.ndarray, score: np.ndarray, prediction: np.ndarray) -> dict:
    real = y == 0
    fake = y == 1
    return {
        "auc": float(roc_auc_score(y, score)),
        "balanced_accuracy": float((prediction[real] == 0).mean() / 2 + (prediction[fake] == 1).mean() / 2),
        "real_fpr": float(prediction[real].mean()),
        "fake_tpr": float(prediction[fake].mean()),
    }


def bootstrap_delta(frame: pd.DataFrame, repeats: int) -> dict:
    rng = np.random.default_rng(SEED)
    y = frame.label.to_numpy(int)
    unique_by_class = {}
    index_by_hash = {}
    for label in (0, 1):
        rows = frame[frame.label == label]
        hashes = rows.sha256.unique()
        unique_by_class[label] = hashes
        index_by_hash.update({(label, value): rows.index[rows.sha256 == value].to_numpy() for value in hashes})
    values = np.empty((repeats, 2))
    a0 = frame.A0_original.to_numpy(float)
    a3 = frame.A3_full.to_numpy(float)
    p0 = frame.A0_pred.to_numpy(bool)
    p3 = frame.A3_pred.to_numpy(bool)
    for iteration in range(repeats):
        chosen = []
        for label in (0, 1):
            hashes = unique_by_class[label]
            draw = rng.choice(hashes, size=len(hashes), replace=True)
            chosen.extend(index_by_hash[label, value] for value in draw)
        ix = np.concatenate(chosen)
        values[iteration, 0] = roc_auc_score(y[ix], a3[ix]) - roc_auc_score(y[ix], a0[ix])
        values[iteration, 1] = (
            ((p3[ix][y[ix] == 0] == 0).mean() + (p3[ix][y[ix] == 1] == 1).mean())
            - ((p0[ix][y[ix] == 0] == 0).mean() + (p0[ix][y[ix] == 1] == 1).mean())
        ) / 2
    return {
        "auc_delta_95ci": np.quantile(values[:, 0], [.025, .975]).tolist(),
        "balanced_accuracy_delta_95ci": np.quantile(values[:, 1], [.025, .975]).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    root = args.root.resolve()
    selection = pd.read_csv(root / "selection.csv", dtype={"id": str})
    expected_ids = set(selection.id)
    if len(selection) != 1600 or len(expected_ids) != 1600:
        raise ValueError("Selection count or IDs changed")
    output = {"dataset": "AIGCDetectBenchmark/test_set.zip", "sample_per_group_and_class": 100,
              "pilot": True, "bootstrap_repeats": args.bootstrap,
              "selection_sha256": digest(root / "selection.csv"), "baselines": {}}
    for baseline in BASELINES:
        score_path = root / "scores" / f"{baseline}.csv"
        raw = pd.read_csv(score_path, dtype={"id": str})
        if set(raw.id) != expected_ids or len(raw) != 4800:
            raise ValueError(f"Score coverage mismatch for {baseline}")
        if set(raw.variant) != {"original", "jpeg", "vae_jpeg"}:
            raise ValueError(f"Missing score branch for {baseline}")
        if raw.duplicated(["id", "variant"]).any():
            raise ValueError(f"Repeated score branch for {baseline}")
        if raw.baseline.nunique() != 1 or raw.baseline.iloc[0] != baseline:
            raise ValueError(f"Wrong score baseline in {score_path}")
        observed = raw.drop_duplicates("id")[["id", "group", "label"]].copy()
        expected = selection[["id", "group", "label"]].copy()
        observed["label"] = observed.label.astype(int)
        if not observed.sort_values("id").reset_index(drop=True).equals(
            expected.sort_values("id").reset_index(drop=True)
        ):
            raise ValueError(f"Score labels or groups differ from frozen selection for {baseline}")
        wide = raw.pivot(index="id", columns="variant", values="logit").reset_index()
        wide = selection[["id", "group", "label", "sha256"]].merge(wide, on="id", validate="one_to_one")
        for name in ("original", "jpeg", "vae_jpeg"):
            wide[name] = pd.to_numeric(wide[name], errors="raise")
        wide["z_x"] = wide.original
        wide["delta_jpeg"] = wide.jpeg - wide.original
        wide["delta_vae"] = wide.vae_jpeg - wide.jpeg
        if not np.isfinite(wide[["z_x", "delta_jpeg", "delta_vae"]].to_numpy()).all():
            raise ValueError("Non-finite features")
        frozen_path = args.models / f"{baseline}_frozen.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        for method in METHODS:
            wide[method], wide[f"{method}_pred"] = frozen_predict(wide, frozen["models"][method])
        wide["A0_pred"] = wide["A0_original_pred"]
        wide["A3_pred"] = wide["A3_full_pred"]
        groups = {}
        for group in selection.group.unique():
            sub = wide[wide.group == group].reset_index(drop=True)
            y = sub.label.to_numpy(int)
            all_metrics = {
                method: metrics(y, sub[method].to_numpy(float), sub[f"{method}_pred"].to_numpy(bool))
                for method in METHODS
            }
            old, new = all_metrics["A0_original"], all_metrics["A3_full"]
            groups[group] = {
                "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                "A0": old, "A3": new, "all_frozen_models": all_metrics,
                "auc_delta": new["auc"] - old["auc"],
                "balanced_accuracy_delta": new["balanced_accuracy"] - old["balanced_accuracy"],
                **bootstrap_delta(sub, args.bootstrap),
            }
        others = [v for k, v in groups.items() if k != "progan"]
        output["baselines"][baseline] = {
            "scores_sha256": digest(score_path), "frozen_model_json_sha256": digest(frozen_path),
            "groups": groups,
            "non_progan_equal_group_macro": {
                "A0_auc": float(np.mean([v["A0"]["auc"] for v in others])),
                "A3_auc": float(np.mean([v["A3"]["auc"] for v in others])),
                "auc_delta": float(np.mean([v["auc_delta"] for v in others])),
                "balanced_accuracy_delta": float(np.mean([v["balanced_accuracy_delta"] for v in others])),
            },
        }
    path = root / "pilot_evaluation.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v["non_progan_equal_group_macro"] for k, v in output["baselines"].items()}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
