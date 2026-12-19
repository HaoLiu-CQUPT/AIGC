#!/usr/bin/env python3
"""Controlled 2x2 score-scale x feature-set matrix on three archived tests.

Each detector uses the same 2257 COCO development images, GroupKFold OOF
threshold selection, StandardScaler and balanced L2 LogisticRegression(C=1).
All test datasets have previously been inspected: diagnostic, not blind proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from five_response_diagnostic import make_frame


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/controlled_scale_feature_matrix_20261014"
DEV = ROOT / "results/unseen_generator_20261008/scores/development"
LOCKED = ROOT / "results/five_response_coco_locked_20261013/scores"
EVALGEN = ROOT / "results/unseen_generator_20261008/scores/test"
AIGC = ROOT / "results/aigc_classic_20261010"
BASELINES = ("npr", "univfd", "rine4")
COCO_GROUPS = ("SD2.1", "SD3.5", "FLUX.1")
EVALGEN_GROUPS = ("GoT", "Infinity", "NOVA", "OmniGen")
AIGC_GROUPS = ("biggan", "ADM", "Glide", "Midjourney",
               "stable_diffusion_v_1_4", "sd_xl", "wukong")
METHODS = {
    "A3_logit": ("z_x", "z_delta_jpeg", "z_delta_vae"),
    "C6_logit": ("z_x", "z_delta_jpeg", "z_delta_vae", "z_relative_position",
                 "z_dual_order", "z_min_margin"),
    "A3_sigmoid": ("s_x", "delta_jpeg", "delta_vae_matched"),
    "C6_sigmoid": ("s_x", "delta_jpeg", "delta_vae_matched", "relative_position",
                   "dual_order", "min_margin"),
}
CONTRASTS = {
    "scale_at_3_inputs": ("A3_sigmoid", "A3_logit"),
    "scale_at_6_inputs": ("C6_sigmoid", "C6_logit"),
    "add_3_on_logit": ("A3_logit", "C6_logit"),
    "add_3_on_sigmoid": ("A3_sigmoid", "C6_sigmoid"),
}
SEED = 20261014


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_frame(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"id": str, "base_image_id": str, "content_id": str})
    if raw.baseline.nunique() != 1 or raw.duplicated(["id", "variant"]).any():
        raise ValueError(f"Bad score file: {path}")
    frame = make_frame(raw)
    if "content_id" in raw:
        meta = raw[raw.variant == "original"][["id", "content_id"]]
        if meta.duplicated("id").any():
            raise ValueError(f"Duplicate content metadata: {path}")
        frame = frame.merge(meta, on="id", validate="one_to_one")
    return frame


def threshold_for_oof(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y, scores)
    bacc = (1 - fpr + tpr) / 2
    best = np.flatnonzero(np.isclose(bacc, bacc.max(), atol=1e-12, rtol=0))
    finite = best[np.isfinite(thresholds[best])]
    candidates = finite if len(finite) else best
    chosen = candidates[np.argmin(np.abs(thresholds[candidates] - .5))]
    return float(thresholds[chosen]), float(bacc[chosen])


def fit_models(dev: pd.DataFrame) -> tuple[dict, dict]:
    y = dev.label.to_numpy(int)
    groups = dev.base_image_id.to_numpy()
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fitted, specs = {}, {}
    for name, columns in METHODS.items():
        x = dev[list(columns)].to_numpy(float)
        oof = np.empty(len(dev), float)
        for train, valid in cv.split(x, y, groups):
            fold = make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", penalty="l2", solver="liblinear",
                max_iter=5000, random_state=SEED))
            fold.fit(x[train], y[train])
            oof[valid] = fold.predict_proba(x[valid])[:, 1]
        threshold, oof_bacc = threshold_for_oof(y, oof)
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", penalty="l2", solver="liblinear",
            max_iter=5000, random_state=SEED))
        model.fit(x, y)
        scale, lr = model.steps[0][1], model.steps[1][1]
        specs[name] = {"features": list(columns), "threshold_oof": threshold,
                       "oof_auc": float(roc_auc_score(y, oof)), "oof_bacc": oof_bacc,
                       "scaler_mean": scale.mean_.tolist(), "scaler_scale": scale.scale_.tolist(),
                       "coefficients_standardized": lr.coef_[0].tolist(),
                       "intercept": float(lr.intercept_[0])}
        fitted[name] = model
    return fitted, specs


def score_frame(frame: pd.DataFrame, models: dict, specs: dict) -> pd.DataFrame:
    scored = frame[["id", "base_image_id", "group", "label", "z_x", "s_x"]].copy()
    if "content_id" in frame:
        scored["content_id"] = frame.content_id
    for name, columns in METHODS.items():
        x = frame[list(columns)].to_numpy(float)
        scored[name] = models[name].predict_proba(x)[:, 1]
        scored[f"{name}_linear"] = models[name].decision_function(x)
        scored[f"{name}_pred"] = scored[name] >= specs[name]["threshold_oof"]
    return scored


def pair(frame: pd.DataFrame, dataset: str, group: str) -> pd.DataFrame:
    if dataset == "aigc":
        return frame[frame.group == group]
    return frame[frame.group.isin(("Real", group))]


def summarize(frame: pd.DataFrame) -> dict:
    y = frame.label.to_numpy(int)
    methods = {"raw_logit": "z_x", "raw_sigmoid": "s_x", **{m: m for m in METHODS}}
    result = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}
    for name, column in methods.items():
        score = frame[column].to_numpy(float)
        result[f"{name}_auc"] = float(roc_auc_score(y, score))
        if name in METHODS:
            linear = frame[f"{name}_linear"].to_numpy(float)
            pred = frame[f"{name}_pred"].to_numpy(bool)
            result[f"{name}_linear_auc"] = float(roc_auc_score(y, linear))
            result[f"{name}_bacc"] = float(((~pred[y == 0]).mean() + pred[y == 1].mean()) / 2)
            result[f"{name}_real_fpr"] = float(pred[y == 0].mean())
            result[f"{name}_prob_exact_0"] = int((score == 0).sum())
            result[f"{name}_prob_exact_1"] = int((score == 1).sum())
    for label, (left, right) in CONTRASTS.items():
        result[f"{label}_delta_auc"] = result[f"{right}_auc"] - result[f"{left}_auc"]
    return result


def audit_and_read(baseline: str, dataset: str, path: Path,
                   development_base_ids: set[str], selection: pd.DataFrame) -> pd.DataFrame:
    frame = read_frame(path)
    if dataset == "coco":
        if len(frame) != 4000 or frame.groupby("group").size().to_dict() != {
            group: 1000 for group in ("Real", *COCO_GROUPS)}:
            raise ValueError("COCO locked sample mismatch")
        if frame.groupby("base_image_id").size().ne(4).any() or len(frame.base_image_id.unique()) != 1000:
            raise ValueError("COCO locked pairing mismatch")
        if development_base_ids & set(frame.base_image_id):
            raise ValueError("COCO locked ID overlap")
    elif dataset == "evalgen":
        if len(frame) != 57288 or set(frame.group) != {"Real", *EVALGEN_GROUPS, "Flux"}:
            raise ValueError("EvalGEN score scope mismatch")
        frame = frame[frame.group.isin(("Real", *EVALGEN_GROUPS))].copy()
        if len(frame) != 46228 or frame[frame.group == "Real"].content_id.nunique() != 1990:
            raise ValueError("EvalGEN strict scope mismatch")
        if development_base_ids & set(frame[frame.group == "Real"].base_image_id):
            raise ValueError("EvalGEN Real ID overlap")
    elif dataset == "aigc":
        actual = frame[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
        expected = selection[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
        if len(frame) != 1600 or not actual.equals(expected):
            raise ValueError("AIGC selection mismatch")
        frame = frame[frame.group.isin(AIGC_GROUPS)].copy()
        if len(frame) != 1400:
            raise ValueError("AIGC seven-group mismatch")
    else:
        raise ValueError(dataset)
    return frame.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="Paired bootstrap iterations per dataset; 0 skips confidence intervals")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)
    selection_path = AIGC / "selection.csv"
    selection = pd.read_csv(selection_path, dtype={"id": str})
    if len(selection) != 1600 or selection.duplicated("id").any():
        raise ValueError("AIGC selection invalid")
    result = {"protocol": {
        "development": "COCO pilot 400 plus 1857 confirm after 126 overlapping base IDs removed",
        "same_for_all_four_methods": "2257 images; StandardScaler; balanced L2 LogisticRegression C=1 liblinear",
        "methods": {k: list(v) for k, v in METHODS.items()},
        "scope": {"coco": "1000 paired base IDs, 4000 images",
                  "evalgen": "4 strict-unseen families vs shared 1990 Real, 46228 images",
                  "aigc": "7 non-ProGAN groups, 100 Real + 100 Fake each, 1400 images"},
        "threshold": "5-fold base-ID GroupKFold OOF maximum balanced accuracy; auxiliary only",
        "primary": "Equal-generator-family macro AUC using predict_proba; also audit linear AUC",
        "status": "Retrospective analysis of previously viewed test datasets; no blind validation",
        "seed": SEED}, "source_sha256": {"aigc_selection": digest(selection_path)},
        "baselines": {}}
    group_records, macro_records = [], []
    for baseline in BASELINES:
        pilot_path = DEV / f"{baseline}_pilot.csv"
        confirm_path = DEV / f"{baseline}_confirm.csv"
        source_paths = {"coco": LOCKED / f"{baseline}_locked.csv",
                        "evalgen": EVALGEN / f"{baseline}_test.csv",
                        "aigc": AIGC / "scores" / f"{baseline}.csv"}
        pilot = read_frame(pilot_path)
        confirm = read_frame(confirm_path)
        overlap = set(pilot.base_image_id) & set(confirm.base_image_id)
        clean = confirm[~confirm.base_image_id.isin(overlap)]
        dev = pd.concat((pilot, clean), ignore_index=True)
        if len(pilot) != 400 or len(clean) != 1857 or len(dev) != 2257 or len(overlap) != 126:
            raise ValueError("Development decontamination mismatch")
        models, specs = fit_models(dev)
        result["baselines"][baseline] = {
            "development": {"pilot": 400, "confirm_clean": 1857,
                            "removed_overlap_base_ids": 126, "n_base_ids": int(dev.base_image_id.nunique()),
                            "models": specs},
            "source_sha256": {"pilot": digest(pilot_path), "confirm": digest(confirm_path),
                              **{name: digest(path) for name, path in source_paths.items()}},
            "tests": {}}
        (OUT / f"{baseline}_frozen.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
        development_base_ids = set(dev.base_image_id)
        for dataset, path in source_paths.items():
            frame = audit_and_read(baseline, dataset, path, development_base_ids, selection)
            scored = score_frame(frame, models, specs)
            groups = {"coco": COCO_GROUPS, "evalgen": EVALGEN_GROUPS, "aigc": AIGC_GROUPS}[dataset]
            scored.to_csv(OUT / "predictions" / f"{baseline}_{dataset}.csv.gz", index=False,
                          compression="gzip")
            group_stats = {}
            for group in groups:
                stats = summarize(pair(scored, dataset, group))
                group_stats[group] = stats
                group_records.append({"baseline": baseline, "dataset": dataset, "group": group, **stats})
            numeric = {key for entry in group_stats.values() for key in entry
                       if key.endswith(("_auc", "_bacc", "_real_fpr"))}
            macro = {key: float(np.mean([group_stats[group][key] for group in groups]))
                     for key in sorted(numeric)}
            result["baselines"][baseline]["tests"][dataset] = {
                "n_images": len(scored), "groups": group_stats, "equal_group_macro": macro}
            macro_records.append({"baseline": baseline, "dataset": dataset, **macro})
            print(baseline, dataset, {k: round(macro[f"{k}_auc"], 4) for k in METHODS}, flush=True)
    pd.DataFrame(group_records).to_csv(OUT / "group_metrics.csv", index=False)
    pd.DataFrame(macro_records).to_csv(OUT / "macro_metrics.csv", index=False)
    (OUT / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.bootstrap:
        # Separate command so the primary table and frozen metadata are available immediately.
        from controlled_scale_feature_matrix_ci import main as bootstrap_main
        bootstrap_main(args.bootstrap)


if __name__ == "__main__":
    main()
