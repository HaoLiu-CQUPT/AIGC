#!/usr/bin/env python3
"""Fixed-weight score diagnostics; no refitting, selection, or new method claim."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from audit_five_response_features import BASELINES, BENCH_GROUPS, DATASETS, EVALGEN_GROUPS, OUT, load
from five_response_cross_detector import FEATURES


FROZEN = Path(__file__).resolve().parent / "results/five_response_cross_detector_20261013/frozen_models.json"


def evaluate_pair(frame: pd.DataFrame, score: np.ndarray, group: str, dataset: str) -> float:
    if dataset == "aigc_benchmark":
        mask = frame.group.eq(group).to_numpy()
    else:
        mask = frame.group.isin(("Real", group)).to_numpy()
    return float(roc_auc_score(frame.label.to_numpy(int)[mask], score[mask]))


def main() -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    rows, ties = [], []
    for baseline in BASELINES:
        dfs, _ = load(baseline)
        pilot = dfs["pilot"]
        spec = frozen["baselines"][baseline]["models"]["C_full"]
        weights = np.asarray(spec["coefficients_standardized"], float)
        mean = np.asarray(spec["scaler_mean"], float)
        scale = np.asarray(spec["scaler_scale"], float)
        ratio_index = list(FEATURES).index("relative_position")
        ratio_limits = pilot.relative_position.quantile([.01, .99]).to_numpy(float)
        for dataset in DATASETS:
            frame = dfs[dataset]
            x = frame[list(FEATURES)].to_numpy(float)
            terms = (x - mean) / scale * weights
            total = terms.sum(axis=1) + float(spec["intercept"])
            clipped_x = x.copy()
            clipped_x[:, ratio_index] = np.clip(x[:, ratio_index], *ratio_limits)
            clipped_terms = (clipped_x - mean) / scale * weights
            clipped_total = clipped_terms.sum(axis=1) + float(spec["intercept"])
            methods = {"raw_sigmoid": frame.s_x.to_numpy(float),
                       "raw_logit": frame.raw_logit.to_numpy(float),
                       "full_probability": expit(total), "full_linear": total,
                       "ratio_clipped_probability": expit(clipped_total),
                       "ratio_clipped_linear": clipped_total}
            for i, name in enumerate(FEATURES):
                methods[f"omit_{name}_linear"] = total - terms[:, i]
            if dataset == "evalgen":
                groups = EVALGEN_GROUPS
            elif dataset == "aigc_benchmark":
                groups = BENCH_GROUPS
            else:
                groups = ("SD2.1", "SD3.5", "FLUX.1")
            for group in groups:
                for name, score in methods.items():
                    rows.append({"baseline": baseline, "dataset": dataset, "group": group,
                                 "method": name, "auc": evaluate_pair(frame, score, group, dataset)})
            for label in (0, 1):
                mask = frame.label.eq(label).to_numpy()
                p = methods["full_probability"][mask]
                pc = methods["ratio_clipped_probability"][mask]
                ties.append({"baseline": baseline, "dataset": dataset, "label": label, "n": len(p),
                             "full_prob_exact_0": int((p == 0).sum()),
                             "full_prob_exact_1": int((p == 1).sum()),
                             "clipped_prob_exact_0": int((pc == 0).sum()),
                             "clipped_prob_exact_1": int((pc == 1).sum()),
                             "ratio_clip_low": float(ratio_limits[0]),
                             "ratio_clip_high": float(ratio_limits[1]),
                             "ratio_clipped_count": int((x[mask, ratio_index] < ratio_limits[0]).sum() +
                                                        (x[mask, ratio_index] > ratio_limits[1]).sum())})
    pd.DataFrame(rows).to_csv(OUT / "fixed_weight_counterfactual_auc.csv", index=False)
    pd.DataFrame(ties).to_csv(OUT / "fusion_score_ties.csv", index=False)
    macro = pd.DataFrame(rows).groupby(["baseline", "dataset", "method"], as_index=False).auc.mean()
    macro.to_csv(OUT / "fixed_weight_counterfactual_macro.csv", index=False)
    print(macro[macro.method.isin(("raw_sigmoid", "full_probability", "full_linear",
                                  "omit_relative_position_linear", "ratio_clipped_probability"))]
          .pivot(index=["baseline", "dataset"], columns="method", values="auc").round(4).to_string())


if __name__ == "__main__":
    main()
