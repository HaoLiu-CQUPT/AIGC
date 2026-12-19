#!/usr/bin/env python3
"""Fixed-weight retrospective audit of the NPR AIGC six-logit anomaly."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from controlled_scale_feature_matrix import AIGC, AIGC_GROUPS, DEV, METHODS, OUT, read_frame


def macro_auc(frame: pd.DataFrame, score: np.ndarray) -> float:
    out = []
    for group in AIGC_GROUPS:
        mask = frame.group.eq(group).to_numpy()
        out.append(roc_auc_score(frame.label.to_numpy(int)[mask], score[mask]))
    return float(np.mean(out))


def main() -> None:
    specs = json.loads((OUT / "npr_frozen.json").read_text(encoding="utf-8"))
    pilot = read_frame(DEV / "npr_pilot.csv")
    confirm = read_frame(DEV / "npr_confirm.csv")
    dev = pd.concat((pilot, confirm[~confirm.base_image_id.isin(pilot.base_image_id)]), ignore_index=True)
    test = read_frame(AIGC / "scores" / "npr.csv")
    test = test[test.group.isin(AIGC_GROUPS)].reset_index(drop=True)
    output = {"status": "post-hoc fixed-weight diagnostic, no model refit", "methods": {}}
    for method in ("C6_logit", "C6_sigmoid"):
        spec = specs[method]
        columns = list(METHODS[method])
        if columns != spec["features"]:
            raise ValueError("Frozen feature mismatch")
        mean = np.asarray(spec["scaler_mean"], float)
        scale = np.asarray(spec["scaler_scale"], float)
        weights = np.asarray(spec["coefficients_standardized"], float)
        x = test[columns].to_numpy(float)
        terms = (x - mean) / scale * weights
        full = terms.sum(axis=1) + spec["intercept"]
        detail = {"full_linear_macro_auc": macro_auc(test, full), "features": {}}
        for j, name in enumerate(columns):
            values = test[name].to_numpy(float)
            dev_values = dev[name].to_numpy(float)
            limits = np.quantile(dev_values, [.01, .99])
            detail["features"][name] = {
                "weight_standardized": float(weights[j]),
                "scale": float(scale[j]),
                "dev_p01_p99": limits.tolist(),
                "test_real_p01_p50_p99": np.quantile(values[test.label == 0], [.01, .5, .99]).tolist(),
                "test_fake_p01_p50_p99": np.quantile(values[test.label == 1], [.01, .5, .99]).tolist(),
                "test_outside_dev_p01_p99": int(((values < limits[0]) | (values > limits[1])).sum()),
                "component_macro_auc": macro_auc(test, terms[:, j]),
                "omit_term_fixed_macro_auc": macro_auc(test, full - terms[:, j]),
                "term_real_median": float(np.median(terms[test.label == 0, j])),
                "term_fake_median": float(np.median(terms[test.label == 1, j])),
            }
        output["methods"][method] = detail
    (OUT / "npr_aigc_six_logit_anomaly.json").write_text(json.dumps(output, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
    for method, detail in output["methods"].items():
        print(method, "full", detail["full_linear_macro_auc"])
        for name, data in detail["features"].items():
            print(name, "component AUC", round(data["component_macro_auc"], 4),
                  "omit fixed AUC", round(data["omit_term_fixed_macro_auc"], 4),
                  "outside dev", data["test_outside_dev_p01_p99"])


if __name__ == "__main__":
    main()
