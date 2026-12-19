#!/usr/bin/env python3
"""Offline feature and frozen-logit contribution audit, without model fitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from five_response_cross_detector import FEATURES, apply_model, features


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/five_response_feature_audit_20261013"
FROZEN = ROOT / "results/five_response_cross_detector_20261013/frozen_models.json"
DEV = ROOT / "results/unseen_generator_20261008/scores/development"
LOCKED = ROOT / "results/five_response_coco_locked_20261013/scores"
EVALGEN = ROOT / "results/unseen_generator_20261008/scores/test"
BENCH = ROOT / "results/aigc_classic_20261010/scores"
BASELINES = ("npr", "univfd", "rine4")
EVALGEN_GROUPS = ("GoT", "Infinity", "NOVA", "OmniGen")
BENCH_GROUPS = ("biggan", "ADM", "Glide", "Midjourney",
                "stable_diffusion_v_1_4", "sd_xl", "wukong")
DATASETS = ("pilot", "confirm_clean", "coco_locked", "evalgen", "aigc_benchmark")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(baseline: str) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    paths = {
        "pilot": DEV / f"{baseline}_pilot.csv",
        "confirm_clean": DEV / f"{baseline}_confirm.csv",
        "coco_locked": LOCKED / f"{baseline}_locked.csv",
        "evalgen": EVALGEN / f"{baseline}_test.csv",
        "aigc_benchmark": BENCH / f"{baseline}.csv",
    }
    dfs = {}
    hashes = {}
    for dataset, path in paths.items():
        raw = pd.read_csv(path, dtype={"id": str, "base_image_id": str})
        if raw.baseline.nunique() != 1 or raw.baseline.iloc[0] != baseline:
            raise ValueError(f"Wrong detector in {path}")
        frame = features(raw)
        if dataset == "confirm_clean":
            frame = frame[~frame.base_image_id.isin(dfs["pilot"].base_image_id)].copy()
        elif dataset == "evalgen":
            frame = frame[frame.group.isin(("Real", *EVALGEN_GROUPS))].copy()
        elif dataset == "aigc_benchmark":
            frame = frame[frame.group.isin(BENCH_GROUPS)].copy()
        frame.reset_index(drop=True, inplace=True)
        if dataset == "pilot" and len(frame) != 400 or dataset == "confirm_clean" and len(frame) != 1857:
            raise ValueError(f"Unexpected development count: {dataset}")
        if dataset == "coco_locked" and len(frame) != 4000:
            raise ValueError("Unexpected COCO locked count")
        if dataset == "evalgen" and len(frame) != 46228:
            raise ValueError("Unexpected EvalGEN strict count")
        if dataset == "aigc_benchmark" and len(frame) != 1400:
            raise ValueError("Unexpected AIGC benchmark count")
        if not np.isfinite(frame[list(FEATURES)].to_numpy()).all():
            raise ValueError("Nonfinite features")
        dfs[dataset], hashes[dataset] = frame, digest(path)
    ids = set(dfs["pilot"].base_image_id) | set(dfs["confirm_clean"].base_image_id)
    if ids & set(dfs["coco_locked"].base_image_id):
        raise ValueError("COCO locked base-ID contamination")
    if ids & set(dfs["evalgen"].query("group=='Real'").base_image_id):
        raise ValueError("EvalGEN Real base-ID contamination")
    return dfs, hashes


def diagnostic_counts(baseline: str, dataset: str, group: str, label: int,
                      sub: pd.DataFrame, terms: np.ndarray) -> dict:
    vals = sub[list(FEATURES)].to_numpy(float)
    den = sub.delta_vae_matched.to_numpy(float)
    pos = list(FEATURES).index("relative_position")
    other_max = np.max(np.abs(np.delete(terms, pos, axis=1)), axis=1)
    return {
        "baseline": baseline, "dataset": dataset, "group": group, "label": label, "n": len(sub),
        "sx_exact_0": int(sub.s_x.eq(0).sum()), "sx_exact_1": int(sub.s_x.eq(1).sum()),
        "sj_exact_0": int(sub.s_jx.eq(0).sum()), "sj_exact_1": int(sub.s_jx.eq(1).sum()),
        "svj_exact_0": int(sub.s_jrx.eq(0).sum()), "svj_exact_1": int(sub.s_jrx.eq(1).sum()),
        "den_abs_lt_1e_6": int((np.abs(den) < 1e-6).sum()),
        "ratio_abs_gt_1000": int((np.abs(sub.relative_position.to_numpy(float)) > 1000).sum()),
        "ratio_term_largest": int((np.abs(terms[:, pos]) > other_max).sum()),
        "max_abs_term_p95": float(np.quantile(np.max(np.abs(terms), axis=1), .95)),
        "dual_order_rate": float(sub.dual_order.mean()),
        "any_exact_saturation_rate": float(np.any((vals[:, 0:1] == 0) | (vals[:, 0:1] == 1), axis=1).mean()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    distribution, contributions, counts, hashes, correlations = [], [], [], {}, []
    for baseline in BASELINES:
        dfs, hashes[baseline] = load(baseline)
        spec = frozen["baselines"][baseline]["models"]["C_full"]
        if spec["features"] != list(FEATURES) or hashes[baseline]["pilot"] != frozen["baselines"][baseline]["development_scores_sha256"]:
            raise ValueError("Frozen fit/source mismatch")
        mu = np.asarray(spec["scaler_mean"], float)
        scale = np.asarray(spec["scaler_scale"], float)
        weights = np.asarray(spec["coefficients_standardized"], float)
        # The feature contribution is exactly w_i * (h_i - pilot_mean_i) / pilot_std_i.
        pilot = dfs["pilot"]
        pilot_quantiles = {label: pilot[pilot.label == label][list(FEATURES)].quantile([.01, .99])
                           for label in (0, 1)}
        for dataset, frame in dfs.items():
            x = frame[list(FEATURES)].to_numpy(float)
            terms = (x - mu) / scale * weights
            frame["C_full"], _ = apply_model(frame, spec)
            frame["term_total"] = terms.sum(axis=1) + float(spec["intercept"])
            for label in (0, 1):
                subset = frame[frame.label == label]
                baseline_sub = pilot[pilot.label == label]
                for feature in FEATURES:
                    values = subset[feature].to_numpy(float)
                    reference = baseline_sub[feature].to_numpy(float)
                    low = float(pilot_quantiles[label].loc[.01, feature])
                    high = float(pilot_quantiles[label].loc[.99, feature])
                    quantiles = np.quantile(values, [.01, .05, .5, .95, .99])
                    distribution.append({
                        "baseline": baseline, "dataset": dataset, "label": label, "feature": feature,
                        "n": len(values), "mean": float(values.mean()), "std": float(values.std()),
                        "p01": quantiles[0], "p05": quantiles[1], "median": quantiles[2],
                        "p95": quantiles[3], "p99": quantiles[4], "min": float(values.min()),
                        "max": float(values.max()), "pilot_p01": low, "pilot_p99": high,
                        "outside_pilot_1_99_rate": float(((values < low) | (values > high)).mean()),
                        "abs_standardized_gt3_rate": float((np.abs((values - mu[list(FEATURES).index(feature)]) /
                                                              scale[list(FEATURES).index(feature)]) > 3).mean()),
                        "ks_D_vs_pilot_same_label": float(ks_2samp(reference, values).statistic),
                    })
                chosen = np.flatnonzero(frame.label.to_numpy(int) == label)
                counts.append(diagnostic_counts(baseline, dataset, "all", label, subset, terms[chosen]))
            if dataset == "evalgen":
                groups = EVALGEN_GROUPS
            elif dataset == "aigc_benchmark":
                groups = BENCH_GROUPS
            else:
                groups = ("SD2.1", "SD3.5", "FLUX.1")
            for group in groups:
                if dataset == "aigc_benchmark":
                    pair = frame[frame.group == group]
                else:
                    pair = frame[frame.group.isin(("Real", group))]
                if pair.label.nunique() != 2:
                    raise ValueError(f"Missing pair {baseline}/{dataset}/{group}")
                y = pair.label.to_numpy(int)
                px = pair[list(FEATURES)].to_numpy(float)
                pt = (px - mu) / scale * weights
                for index, feature in enumerate(FEATURES):
                    component = pt[:, index]
                    contributions.append({
                        "baseline": baseline, "dataset": dataset, "group": group, "feature": feature,
                        "standardized_coefficient": weights[index],
                        "effective_coefficient": weights[index] / scale[index],
                        "component_auc": float(roc_auc_score(y, component)),
                        "mean_fake_minus_real_component": float(component[y == 1].mean() - component[y == 0].mean()),
                        "median_real_component": float(np.median(component[y == 0])),
                        "median_fake_component": float(np.median(component[y == 1])),
                        "abs_component_p95": float(np.quantile(np.abs(component), .95)),
                    })
                correlations.append({"baseline": baseline, "dataset": dataset, "group": group,
                                     "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                                     "raw_auc": float(roc_auc_score(y, pair.s_x)),
                                     "C_full_auc": float(roc_auc_score(y, pair.C_full)),
                                     "delta_auc": float(roc_auc_score(y, pair.C_full) - roc_auc_score(y, pair.s_x)),
                                     "mean_total_logit_gap": float(pair.loc[y == 1, "term_total"].mean() -
                                                                   pair.loc[y == 0, "term_total"].mean())})
                if dataset != "pilot":
                    for label in (0, 1):
                        sub = pair[pair.label == label]
                        term_sub = pt[y == label]
                        counts.append(diagnostic_counts(baseline, dataset, group, label, sub, term_sub))
    pd.DataFrame(distribution).to_csv(OUT / "feature_distribution.csv", index=False)
    pd.DataFrame(contributions).to_csv(OUT / "component_contributions.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "numeric_counts.csv", index=False)
    pd.DataFrame(correlations).to_csv(OUT / "group_auc.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps({
        "status": "retrospective offline diagnostic; no fitting or parameter changes",
        "development": "original 400-image pilot", "feature_definition": list(FEATURES),
        "frozen_models_sha256": digest(FROZEN), "score_file_sha256": hashes,
        "dataset_scope": {"coco_locked": "4000 paired images", "evalgen": "4 strict unseen families and shared Real",
                          "aigc_benchmark": "7 non-ProGAN fixed-sample groups"}}, indent=2), encoding="utf-8")
    print("feature distribution rows", len(distribution), "component rows", len(contributions),
          "numeric count rows", len(counts))


if __name__ == "__main__":
    main()
