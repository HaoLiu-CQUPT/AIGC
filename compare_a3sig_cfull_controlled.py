#!/usr/bin/env python3
"""Controlled A3_sigmoid versus C_full comparison for three detectors.

Both models use the same sigmoid branch scores, DDA-COCO development images,
estimator, regularization and test images. Only three derived inputs differ.
This is retrospective analysis of previously viewed external test sets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from five_response_cross_detector import features


ROOT = Path(__file__).resolve().parent
DEV = ROOT / "results/unseen_generator_20261008/scores/development"
EVALGEN = ROOT / "results/unseen_generator_20261008/scores/test"
AIGC = ROOT / "results/aigc_classic_20261010"
OUT = ROOT / "results/a3sig_vs_cfull_controlled_20261013"
BASELINES = ("npr", "univfd", "rine4")
EVALGEN_GROUPS = ("GoT", "Infinity", "NOVA", "OmniGen")
AIGC_GROUPS = ("biggan", "ADM", "Glide", "Midjourney", "stable_diffusion_v_1_4", "sd_xl", "wukong")
FEATURES = {
    "A3_sigmoid": ("s_x", "delta_jpeg", "delta_vae_matched"),
    "C_full": ("s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin"),
}
SEED = 20261013
BOOTSTRAPS = 1000


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_features(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"id": str, "base_image_id": str, "content_id": str})
    if raw.groupby("id").content_id.nunique().ne(1).any() if "content_id" in raw else False:
        raise ValueError(f"Conflicting content ID in {path}")
    result = features(raw)
    if "content_id" in raw:
        result = result.merge(raw[raw.variant == "original"][["id", "content_id"]],
                              on="id", validate="one_to_one")
    return result


def fitted_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, threshold = roc_curve(y, p)
    scores = (1 - fpr + tpr) / 2
    tied = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-12, rtol=0))
    finite = tied[np.isfinite(threshold[tied])]
    candidates = finite if len(finite) else tied
    return float(threshold[candidates[np.argmin(np.abs(threshold[candidates] - .5))]])


def fit_pair(dev: pd.DataFrame) -> tuple[dict, dict]:
    x_models, specs = {}, {}
    y = dev.label.to_numpy(int)
    for name, columns in FEATURES.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", penalty="l2", solver="liblinear",
            max_iter=5000, random_state=SEED
        ))
        x = dev[list(columns)].to_numpy(float)
        model.fit(x, y)
        threshold = fitted_threshold(y, model.predict_proba(x)[:, 1])
        scale, lr = model.steps[0][1], model.steps[1][1]
        specs[name] = {"features": columns, "threshold": threshold,
                       "scaler_mean": scale.mean_.tolist(), "scaler_scale": scale.scale_.tolist(),
                       "coef_standardized": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
        x_models[name] = model
    return x_models, specs


def evaluate_group(df: pd.DataFrame, group: str) -> dict:
    sub = df[df.group.isin(("Real", group))]
    y = sub.label.to_numpy(int)
    metrics = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}
    for name in FEATURES:
        p = sub[name].to_numpy(float)
        pred = sub[f"{name}_pred"].to_numpy(bool)
        metrics[f"{name}_auc"] = float(roc_auc_score(y, p))
        metrics[f"{name}_bacc"] = float(((~pred[y == 0]).mean() + pred[y == 1].mean()) / 2)
        metrics[f"{name}_real_fpr"] = float(pred[y == 0].mean())
    metrics["delta_auc"] = metrics["C_full_auc"] - metrics["A3_sigmoid_auc"]
    metrics["delta_bacc"] = metrics["C_full_bacc"] - metrics["A3_sigmoid_bacc"]
    return metrics


def evalgen_ci(df: pd.DataFrame, groups: tuple[str, ...], baseline: str) -> list[float]:
    rng = np.random.default_rng(SEED + BASELINES.index(baseline))
    real = df[df.group == "Real"].sort_values("id")
    real_ids = real.content_id.to_numpy()
    if len(real_ids) != 1990 or len(np.unique(real_ids)) != 1990:
        raise ValueError("EvalGEN Real audit failed")
    pairs = {}
    for group in groups:
        fake = df[df.group == group].sort_values("id")
        prompts = np.sort(fake.content_id.unique())
        if len(prompts) != 553:
            raise ValueError("EvalGEN prompt audit failed")
        fidx = pd.Index(prompts).get_indexer(fake.content_id)
        pair = pd.concat((real, fake), ignore_index=True)
        pairs[group] = (pair.label.to_numpy(int), pair.A3_sigmoid.to_numpy(float),
                        pair.C_full.to_numpy(float), fidx, len(prompts))
    diffs = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        rcount = rng.multinomial(len(real), np.full(len(real), 1 / len(real)))
        group_diffs = []
        for group in groups:
            y, a, c, fidx, n_prompt = pairs[group]
            fcount = rng.multinomial(n_prompt, np.full(n_prompt, 1 / n_prompt))
            weights = np.r_[rcount, fcount[fidx]]
            group_diffs.append(roc_auc_score(y, c, sample_weight=weights)
                               - roc_auc_score(y, a, sample_weight=weights))
        diffs[i] = np.mean(group_diffs)
    return np.quantile(diffs, [.025, .975]).tolist()


def aigc_ci(df: pd.DataFrame, groups: tuple[str, ...], baseline: str) -> list[float]:
    rng = np.random.default_rng(SEED + 10 + BASELINES.index(baseline))
    pairs = {}
    for group in groups:
        sub = df[df.group == group].sort_values("id")
        y = sub.label.to_numpy(int)
        if (y == 0).sum() != 100 or (y == 1).sum() != 100:
            raise ValueError("AIGC group audit failed")
        pairs[group] = (y, sub.A3_sigmoid.to_numpy(float), sub.C_full.to_numpy(float))
    diffs = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        group_diffs = []
        for group in groups:
            y, a, c = pairs[group]
            chosen = np.r_[rng.choice(np.flatnonzero(y == 0), 100, replace=True),
                           rng.choice(np.flatnonzero(y == 1), 100, replace=True)]
            group_diffs.append(roc_auc_score(y[chosen], c[chosen])
                               - roc_auc_score(y[chosen], a[chosen]))
        diffs[i] = np.mean(group_diffs)
    return np.quantile(diffs, [.025, .975]).tolist()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selections = pd.read_csv(AIGC / "selection.csv", dtype={"id": str})
    if len(selections) != 1600 or selections.duplicated("id").any():
        raise ValueError("AIGC selection audit failed")
    output = {"protocol": {
        "design": "Only three extra response features differ between A3_sigmoid and C_full",
        "development": "DDA-COCO pilot 400 + confirm 1857 after base-ID decontamination",
        "estimator": "StandardScaler + class-balanced L2 LogisticRegression(C=1, liblinear)",
        "threshold": "fitted-development maximum balanced accuracy, separately for each model",
        "tests": ["EvalGEN strict-unseen four-family macro", "AIGCDetectBenchmark seven non-ProGAN-family macro"],
        "status": "retrospective; both test datasets were previously analyzed",
        "bootstrap": "1000 paired iterations; EvalGEN Real by ID and fake by prompt; AIGC by group and label",
    }, "sources": {"aigc_selection_sha256": digest(AIGC / "selection.csv")}, "audits": {}, "results": {}}
    records = []
    for baseline in BASELINES:
        pilot_path = DEV / f"{baseline}_pilot.csv"
        confirm_path = DEV / f"{baseline}_confirm.csv"
        evalgen_path = EVALGEN / f"{baseline}_test.csv"
        aigc_path = AIGC / "scores" / f"{baseline}.csv"
        output["sources"][baseline] = {str(p.relative_to(ROOT)): digest(p)
                                       for p in (pilot_path, confirm_path, evalgen_path, aigc_path)}
        pilot = read_features(pilot_path)
        confirm = read_features(confirm_path)
        overlap = set(pilot.base_image_id) & set(confirm.base_image_id)
        clean = confirm[~confirm.base_image_id.isin(overlap)]
        dev = pd.concat((pilot, clean), ignore_index=True)
        if len(pilot) != 400 or len(clean) != 1857 or len(dev) != 2257 or len(overlap) != 126:
            raise ValueError("Development audit failed")
        models, specs = fit_pair(dev)
        output["audits"][baseline] = {"pilot": 400, "confirm_clean": 1857,
                                      "overlap_base_ids_removed": 126, "development": 2257,
                                      "models": specs}
        (OUT / f"{baseline}_frozen.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
        output["results"][baseline] = {}
        for dataset, path, groups in (("evalgen", evalgen_path, EVALGEN_GROUPS),
                                      ("aigc", aigc_path, AIGC_GROUPS)):
            df = read_features(path)
            if dataset == "aigc":
                expected = selections[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
                actual = df[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
                if not expected.equals(actual):
                    raise ValueError("AIGC scores mismatch selection")
            else:
                if len(df) != 57288 or set(df.group) != {"Real", *EVALGEN_GROUPS, "Flux"}:
                    raise ValueError("EvalGEN sample audit failed")
            for name, columns in FEATURES.items():
                df[name] = models[name].predict_proba(df[list(columns)].to_numpy(float))[:, 1]
                df[f"{name}_pred"] = df[name] >= specs[name]["threshold"]
            group_stats = {}
            for group in groups:
                stat = evaluate_group(df, group)
                group_stats[group] = stat
                records.append({"dataset": dataset, "baseline": baseline, "generator": group, **stat})
            macro = {metric: float(np.mean([group_stats[g][metric] for g in groups]))
                     for metric in ("A3_sigmoid_auc", "C_full_auc", "delta_auc", "A3_sigmoid_bacc",
                                    "C_full_bacc", "delta_bacc", "A3_sigmoid_real_fpr", "C_full_real_fpr")}
            ci = evalgen_ci(df, groups, baseline) if dataset == "evalgen" else aigc_ci(df, groups, baseline)
            output["results"][baseline][dataset] = {"n_test_images": len(df),
                                                      "equal_family_macro": macro,
                                                      "delta_auc_95ci": ci,
                                                      "groups": group_stats}
            print(dataset, baseline, {"A3_sigmoid": round(macro["A3_sigmoid_auc"], 4),
                                      "C_full": round(macro["C_full_auc"], 4),
                                      "delta": round(macro["delta_auc"], 4),
                                      "95ci": [round(x, 4) for x in ci]})
    pd.DataFrame(records).to_csv(OUT / "group_metrics.csv", index=False)
    (OUT / "evaluation.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
