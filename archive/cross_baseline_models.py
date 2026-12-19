#!/usr/bin/env python3
"""Freeze development fusion models, then evaluate a separately scored locked set."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = {
    "A0_original": ["original"],
    "A1_jpeg": ["original", "delta_jpeg"],
    "A2_vae": ["original", "delta_vae"],
    "A3_full": ["original", "delta_jpeg", "delta_vae"],
    "B_response": ["delta_jpeg", "delta_vae"],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wide(path):
    data = pd.read_csv(path, dtype={"base_image_id": str})
    keys = ["id", "base_image_id", "group", "label", "split", "baseline"]
    wide = data.pivot(index=keys, columns="variant", values="logit").reset_index()
    required = {"original", "jpeg", "vae_jpeg"}
    if not required.issubset(wide.columns):
        raise ValueError(f"Missing variants: {required - set(wide.columns)}")
    wide["delta_jpeg"] = wide["jpeg"] - wide["original"]
    wide["delta_vae"] = wide["vae_jpeg"] - wide["jpeg"]
    if not np.isfinite(wide[["original", "jpeg", "vae_jpeg"]].to_numpy()).all():
        raise ValueError("Non-finite logits")
    return wide


def best_threshold(y, probability):
    fpr, tpr, thresholds = roc_curve(y, probability)
    bacc = (tpr + 1 - fpr) / 2
    return float(thresholds[np.nanargmax(bacc)])


def fit(args):
    pilot = load_wide(args.pilot)
    confirm = load_wide(args.confirm)
    overlap = set(pilot.base_image_id) & set(confirm.base_image_id)
    clean_confirm = confirm[~confirm.base_image_id.isin(overlap)].copy()
    development = pd.concat([pilot, clean_confirm], ignore_index=True)
    y = development.label.to_numpy()
    frozen = {"baseline": args.baseline, "feature_sets": FEATURES, "models": {}, "thresholds": {}}
    diagnostics = []
    for name, columns in FEATURES.items():
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=20260929),
        )
        model.fit(development[columns], y)
        probability = model.predict_proba(development[columns])[:, 1]
        threshold = best_threshold(y, probability)
        frozen["models"][name] = model
        frozen["thresholds"][name] = threshold
        diagnostics.append(
            {
                "baseline": args.baseline,
                "model": name,
                "n": len(y),
                "roc_auc_resubstitution": roc_auc_score(y, probability),
                "balanced_accuracy_resubstitution": balanced_accuracy_score(y, probability >= threshold),
                "threshold": threshold,
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen, args.out)
    metadata = {
        "baseline": args.baseline,
        "pilot": str(args.pilot),
        "pilot_sha256": sha256(args.pilot),
        "confirm": str(args.confirm),
        "confirm_sha256": sha256(args.confirm),
        "pilot_rows": len(pilot),
        "confirm_rows": len(confirm),
        "confirm_rows_after_base_id_decontamination": len(clean_confirm),
        "overlapping_base_ids_removed": len(overlap),
        "development_rows": len(development),
        "model_file": str(args.out),
        "model_sha256": sha256(args.out),
        "locked_data_seen": False,
        "features": FEATURES,
        "estimator": "StandardScaler + LogisticRegression(C=1,class_weight=balanced)",
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(diagnostics).to_csv(args.out.with_name(args.out.stem + "_development_diagnostics.csv"), index=False)
    print(json.dumps(metadata, indent=2))


def bootstrap_delta(data, score_a, score_b, repeats=10000, seed=20260929):
    base_ids = data.base_image_id.unique()
    groups = {base: np.flatnonzero(data.base_image_id.to_numpy() == base) for base in base_ids}
    rng = np.random.default_rng(seed)
    values = np.empty(repeats)
    y = data.label.to_numpy()
    for i in range(repeats):
        sampled = rng.choice(base_ids, size=len(base_ids), replace=True)
        idx = np.concatenate([groups[base] for base in sampled])
        values[i] = roc_auc_score(y[idx], score_b[idx]) - roc_auc_score(y[idx], score_a[idx])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def evaluate(args):
    data = load_wide(args.locked)
    frozen = joblib.load(args.models)
    if frozen["baseline"] != args.baseline:
        raise ValueError("Baseline/model mismatch")
    y = data.label.to_numpy()
    scores, predictions = {}, {}
    metrics = []
    for name, columns in FEATURES.items():
        probability = frozen["models"][name].predict_proba(data[columns])[:, 1]
        prediction = probability >= frozen["thresholds"][name]
        scores[name] = probability
        predictions[name] = prediction
        metrics.append(
            {
                "baseline": args.baseline,
                "scope": "overall",
                "model": name,
                "n": len(data),
                "roc_auc": roc_auc_score(y, probability),
                "balanced_accuracy": balanced_accuracy_score(y, prediction),
                "real_false_positive_rate": float(prediction[data.group.to_numpy() == "Real"].mean()),
            }
        )
        for generator in ("SD2.1", "SD3.5", "FLUX.1"):
            mask = data.group.isin(["Real", generator]).to_numpy()
            metrics.append(
                {
                    "baseline": args.baseline,
                    "scope": generator,
                    "model": name,
                    "n": int(mask.sum()),
                    "roc_auc": roc_auc_score(y[mask], probability[mask]),
                    "balanced_accuracy": balanced_accuracy_score(y[mask], prediction[mask]),
                    "real_false_positive_rate": float(prediction[data.group.to_numpy() == "Real"].mean()),
                }
            )
    comparisons = []
    correct_a = predictions["A0_original"] == y
    for other in ("A1_jpeg", "A2_vae", "A3_full", "B_response"):
        low, high = bootstrap_delta(data, scores["A0_original"], scores[other])
        correct_b = predictions[other] == y
        fixed = int((~correct_a & correct_b).sum())
        broken = int((correct_a & ~correct_b).sum())
        pvalue = 1.0 if fixed + broken == 0 else binomtest(min(fixed, broken), fixed + broken, 0.5).pvalue
        comparisons.append(
            {
                "baseline": args.baseline,
                "comparison": f"{other}-A0_original",
                "auc_delta": roc_auc_score(y, scores[other]) - roc_auc_score(y, scores["A0_original"]),
                "auc_delta_ci_low": low,
                "auc_delta_ci_high": high,
                "balanced_accuracy_delta": balanced_accuracy_score(y, predictions[other])
                - balanced_accuracy_score(y, predictions["A0_original"]),
                "real_fpr_delta": float(predictions[other][data.group.to_numpy() == "Real"].mean())
                - float(predictions["A0_original"][data.group.to_numpy() == "Real"].mean()),
                "A_wrong_other_correct": fixed,
                "A_correct_other_wrong": broken,
                "mcnemar_exact_p": pvalue,
            }
        )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(out / f"{args.baseline}_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / f"{args.baseline}_comparisons.csv", index=False)
    prediction_table = data[["id", "base_image_id", "group", "label"]].copy()
    for name in FEATURES:
        prediction_table[f"{name}_score"] = scores[name]
        prediction_table[f"{name}_prediction"] = predictions[name].astype(int)
    prediction_table.to_csv(out / f"{args.baseline}_locked_predictions.csv", index=False)
    result = {
        "baseline": args.baseline,
        "locked_scores": str(args.locked),
        "locked_scores_sha256": sha256(args.locked),
        "frozen_models": str(args.models),
        "frozen_models_sha256": sha256(args.models),
        "locked_rows": len(data),
        "comparisons": comparisons,
    }
    (out / f"{args.baseline}_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--baseline", required=True)
    fit_parser.add_argument("--pilot", type=Path, required=True)
    fit_parser.add_argument("--confirm", type=Path, required=True)
    fit_parser.add_argument("--out", type=Path, required=True)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--baseline", required=True)
    eval_parser.add_argument("--locked", type=Path, required=True)
    eval_parser.add_argument("--models", type=Path, required=True)
    eval_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args) if args.command == "fit" else evaluate(args)


if __name__ == "__main__":
    main()
