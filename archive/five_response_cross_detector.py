#!/usr/bin/env python3
"""Fit and evaluate the original five-response C_full for NPR/UnivFD/RINE.

Fit reads only DDA-COCO pilot branch scores. Evaluate reads frozen fit artifacts
and the already-selected AIGCDetectBenchmark test subset. No test-set fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DEV = ROOT / "results/unseen_generator_20261008/scores/development"
BENCH = ROOT / "results/aigc_classic_20261010"
OUT = ROOT / "results/five_response_cross_detector_20261013"
BASELINES = ("npr", "univfd", "rine4")
FEATURES = ("s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin")
FEATURE_SETS = {"A_sx": ["s_x"], "C_full": list(FEATURES)}
CS = (.01, .1, 1., 10., 100.)
SEED = 20260923
GROUPS = ("progan", "biggan", "ADM", "Glide", "Midjourney", "stable_diffusion_v_1_4", "sd_xl", "wukong")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def features(raw: pd.DataFrame, selection: pd.DataFrame | None = None) -> pd.DataFrame:
    if set(raw.variant) != {"original", "jpeg", "vae_jpeg"} or raw.duplicated(["id", "variant"]).any():
        raise ValueError("Missing or duplicated branch")
    if raw.groupby("id").variant.nunique().ne(3).any():
        raise ValueError("An image has fewer than three branches")
    if raw.groupby("id").label.nunique().ne(1).any() or raw.groupby("id").group.nunique().ne(1).any():
        raise ValueError("Conflicting labels or groups")
    meta = raw.drop_duplicates("id")[["id", "base_image_id", "group", "label"]]
    if selection is not None:
        expected = selection[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
        actual = meta[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
        if not expected.equals(actual):
            raise ValueError("Scores do not match selected test IDs, groups and labels")
        meta = selection[["id", "group", "label", "sha256"]].merge(
            meta[["id", "base_image_id"]], on="id", validate="one_to_one"
        )
    wide = raw.pivot(index="id", columns="variant", values="fake_score").reset_index()
    logit = raw[raw.variant == "original"][["id", "logit"]].rename(columns={"logit": "raw_logit"})
    df = meta.merge(wide, on="id", validate="one_to_one").merge(logit, on="id", validate="one_to_one")
    df["s_x"], df["s_jx"], df["s_jrx"] = df.original, df.jpeg, df.vae_jpeg
    df["delta_jpeg"] = df.s_jx - df.s_x
    df["delta_vae_matched"] = df.s_jrx - df.s_jx
    df["relative_position"] = (df.s_x - df.s_jx) / (df.s_jrx - df.s_jx + 1e-8)
    df["dual_order"] = ((df.s_jx < df.s_x) & (df.s_x < df.s_jrx)).astype(int)
    df["min_margin"] = np.minimum(df.s_x - df.s_jx, df.s_jrx - df.s_x)
    if not np.isfinite(df[list(FEATURES) + ["raw_logit"]].to_numpy(float)).all():
        raise ValueError("Nonfinite feature or logit")
    return df.sort_values("id").reset_index(drop=True)


def model(c: float) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=c, class_weight="balanced", penalty="l2",
                                   solver="liblinear", max_iter=5000, random_state=SEED)),
    ])


def threshold_for(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    vals = np.unique(np.r_[0., p, 1.])
    candidates = (vals[:-1] + vals[1:]) / 2
    scores = np.array([balanced_accuracy_score(y, p >= t) for t in candidates])
    best = np.flatnonzero(scores == scores.max())
    k = best[np.argmin(np.abs(candidates[best] - .5))]
    return float(candidates[k]), float(scores[k])


def fit() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"protocol": {
        "development": "DDA-COCO pilot only, 400 labelled images per detector",
        "test": "AIGCDetectBenchmark official test_set.zip fixed 1600-image sample",
        "features": list(FEATURES), "score_type": "stored sigmoid fake_score",
        "feature_definitions": {
            "delta_jpeg": "s_jx-s_x", "delta_vae_matched": "s_jrx-s_jx",
            "relative_position": "(s_x-s_jx)/(s_jrx-s_jx+1e-8)",
            "dual_order": "1[s_jx<s_x<s_jrx]", "min_margin": "min(s_x-s_jx,s_jrx-s_x)",
        },
        "estimator": "StandardScaler + class-balanced L2 LogisticRegression(liblinear)",
        "C_grid": list(CS), "selection": "5-fold GroupKFold mean AUC; tie chooses smaller C",
        "threshold": "OOF balanced accuracy maximum; tie nearest 0.5", "seed": SEED,
        "primary_comparison": "C_full vs original sigmoid fake_score on 7 non-ProGAN groups, equal macro",
        "secondary": "A_sx learned single-input calibration; raw logit AUC diagnostic",
    }, "baselines": {}}
    for baseline in BASELINES:
        path = DEV / f"{baseline}_pilot.csv"
        raw = pd.read_csv(path, dtype={"id": str, "base_image_id": str})
        if raw.baseline.nunique() != 1 or raw.baseline.iloc[0] != baseline:
            raise ValueError(f"Wrong baseline: {path}")
        df = features(raw)
        if len(df) != 400 or len(raw) != 1200:
            raise ValueError(f"Unexpected development sample count: {baseline}")
        y = df.label.to_numpy(int)
        groups = df.base_image_id.to_numpy()
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        details = {"development_scores_sha256": digest(path), "n_development": len(df), "models": {}}
        for name, columns in FEATURE_SETS.items():
            x = df[columns].to_numpy(float)
            scores = {}
            for c in CS:
                vals = []
                for train, valid in cv.split(x, y, groups):
                    m = model(c).fit(x[train], y[train])
                    vals.append(float(roc_auc_score(y[valid], m.predict_proba(x[valid])[:, 1])))
                scores[str(c)] = vals
            best_c = max(CS, key=lambda c: (np.mean(scores[str(c)]), -c))
            oof = np.empty(len(df))
            for train, valid in cv.split(x, y, groups):
                m = model(best_c).fit(x[train], y[train])
                oof[valid] = m.predict_proba(x[valid])[:, 1]
            threshold, bacc = threshold_for(y, oof)
            final = model(best_c).fit(x, y)
            scale = final.named_steps["scale"]
            lr = final.named_steps["lr"]
            details["models"][name] = {
                "features": columns, "cv_fold_auc": scores, "selected_C": best_c,
                "oof_auc": float(roc_auc_score(y, oof)), "oof_bacc_at_threshold": bacc,
                "threshold": threshold, "scaler_mean": scale.mean_.tolist(),
                "scaler_scale": scale.scale_.tolist(),
                "coefficients_standardized": lr.coef_[0].tolist(),
                "intercept": float(lr.intercept_[0]),
            }
        result["baselines"][baseline] = details
    path = OUT / "frozen_models.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Frozen {path} SHA-256 {digest(path)}")
    for key, value in result["baselines"].items():
        print(key, {name: {"C": m["selected_C"], "threshold": m["threshold"], "oof_auc": m["oof_auc"]}
                    for name, m in value["models"].items()})


def apply_model(df: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    x = df[spec["features"]].to_numpy(float)
    mean = np.asarray(spec["scaler_mean"])
    scale = np.asarray(spec["scaler_scale"])
    weights = np.asarray(spec["coefficients_standardized"])
    p = expit(((x - mean) / scale) @ weights + spec["intercept"])
    return p, p >= spec["threshold"]


def metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    real, fake = y == 0, y == 1
    return {"auc": float(roc_auc_score(y, score)),
            "bacc": float(((~pred[real]).mean() + pred[fake].mean()) / 2),
            "fpr": float(pred[real].mean()), "tpr": float(pred[fake].mean())}


def paired_macro_bootstrap(df: pd.DataFrame, repeats: int = 1000) -> dict:
    """Resample real/fake images within each non-ProGAN generator jointly for methods."""
    rng = np.random.default_rng(20261013)
    pair = {}
    for group in GROUPS[1:]:
        sub = df[df.group == group].reset_index(drop=True)
        if sub.sha256.nunique() != len(sub):
            raise ValueError("Unexpected duplicate content within group")
        pair[group] = sub
    deltas = np.empty((repeats, 2))
    for iteration in range(repeats):
        aucs, baccs = [], []
        for group in GROUPS[1:]:
            sub = pair[group]
            y = sub.label.to_numpy(int)
            chosen = np.concatenate([rng.choice(np.flatnonzero(y == label), 100, replace=True)
                                     for label in (0, 1)])
            ys = y[chosen]
            raw = sub.raw_sigmoid.to_numpy(float)[chosen]
            full = sub.C_full.to_numpy(float)[chosen]
            raw_pred = sub.raw_sigmoid_pred.to_numpy(bool)[chosen]
            full_pred = sub.C_full_pred.to_numpy(bool)[chosen]
            aucs.append(roc_auc_score(ys, full) - roc_auc_score(ys, raw))
            baccs.append(((~full_pred[ys == 0]).mean() + full_pred[ys == 1].mean()
                          - (~raw_pred[ys == 0]).mean() - raw_pred[ys == 1].mean()) / 2)
        deltas[iteration] = np.mean(aucs), np.mean(baccs)
    return {"repeats": repeats,
            "delta_auc_95ci": np.quantile(deltas[:, 0], [.025, .975]).tolist(),
            "delta_bacc_95ci": np.quantile(deltas[:, 1], [.025, .975]).tolist()}


def evaluate() -> None:
    frozen_path = OUT / "frozen_models.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    selection_path = BENCH / "selection.csv"
    selection = pd.read_csv(selection_path, dtype={"id": str})
    if len(selection) != 1600 or selection.duplicated("id").any():
        raise ValueError("Unexpected test selection")
    if selection.groupby(["group", "label"]).size().to_dict() != {
        (group, label): 100 for group in GROUPS for label in (0, 1)
    }:
        raise ValueError("Unexpected group balance")
    output = {"dataset": "AIGCDetectBenchmark/test_set.zip", "scope": "fixed 1600-image test sample",
              "frozen_models_sha256": digest(frozen_path), "selection_sha256": digest(selection_path),
              "baselines": {}}
    all_rows = []
    for baseline in BASELINES:
        score_path = BENCH / "scores" / f"{baseline}.csv"
        raw = pd.read_csv(score_path, dtype={"id": str, "base_image_id": str})
        if len(raw) != 4800 or raw.baseline.nunique() != 1 or raw.baseline.iloc[0] != baseline:
            raise ValueError(f"Unexpected test score file: {baseline}")
        df = features(raw, selection)
        if len(df) != 1600:
            raise ValueError("Incomplete test scores")
        df["raw_sigmoid"] = df.s_x
        df["raw_sigmoid_pred"] = df.s_x >= .5
        for name in FEATURE_SETS:
            df[name], df[f"{name}_pred"] = apply_model(df, frozen["baselines"][baseline]["models"][name])
        per_group = {}
        for group in GROUPS:
            sub = df[df.group == group]
            y = sub.label.to_numpy(int)
            methods = {name: metrics(y, sub[name].to_numpy(float), sub[f"{name}_pred"].to_numpy(bool))
                       for name in ("raw_sigmoid", "A_sx", "C_full")}
            methods["raw_logit_auc"] = float(roc_auc_score(y, sub.raw_logit))
            per_group[group] = methods
            all_rows.append({"baseline": baseline, "group": group,
                             **{f"{name}_{metric}": value for name, stats in methods.items()
                                if isinstance(stats, dict) for metric, value in stats.items()},
                             "raw_logit_auc": methods["raw_logit_auc"],
                             "delta_auc": methods["C_full"]["auc"] - methods["raw_sigmoid"]["auc"]})
        seven = [per_group[group] for group in GROUPS if group != "progan"]
        macro = {name: {metric: float(np.mean([g[name][metric] for g in seven]))
                        for metric in ("auc", "bacc", "fpr", "tpr")}
                 for name in ("raw_sigmoid", "A_sx", "C_full")}
        macro["raw_logit_auc"] = float(np.mean([g["raw_logit_auc"] for g in seven]))
        macro["delta_auc_C_full_minus_raw"] = macro["C_full"]["auc"] - macro["raw_sigmoid"]["auc"]
        macro["delta_bacc_C_full_minus_raw"] = macro["C_full"]["bacc"] - macro["raw_sigmoid"]["bacc"]
        output["baselines"][baseline] = {
            "scores_sha256": digest(score_path), "groups": per_group,
            "non_progan_equal_group_macro": macro,
            "paired_stratified_macro_bootstrap": paired_macro_bootstrap(df),
            "score_saturation": {"original_zero": int(df.s_x.eq(0).sum()),
                                 "original_one": int(df.s_x.eq(1).sum())},
        }
        df[["id", "group", "label", "s_x", "s_jx", "s_jrx", *FEATURES[1:],
            "raw_sigmoid", "raw_logit", "A_sx", "C_full"]].to_csv(OUT / f"{baseline}_predictions.csv", index=False)
    pd.DataFrame(all_rows).to_csv(OUT / "group_metrics.csv", index=False)
    (OUT / "evaluation.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    for baseline, value in output["baselines"].items():
        print(baseline, value["non_progan_equal_group_macro"], value["score_saturation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit", "evaluate"))
    args = parser.parse_args()
    if args.command == "fit":
        fit()
    else:
        evaluate()
