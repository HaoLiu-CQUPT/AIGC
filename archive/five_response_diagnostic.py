#!/usr/bin/env python3
"""Controlled retrospective ablations explaining A3_full versus C_full.

Fits only on DDA-COCO pilot/clean confirm, evaluates frozen fits on EvalGEN.
All comparisons share the same detector, images, splits and LogisticRegression
settings. EvalGEN was previously viewed, so this is diagnosis, not confirmation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from five_response_cross_detector import features


ROOT = Path(__file__).resolve().parent
DEV = ROOT / "results/unseen_generator_20261008/scores/development"
TEST = ROOT / "results/unseen_generator_20261008/scores/test"
OUT = ROOT / "results/five_response_diagnostic_20261013"
FROZEN = ROOT / "results/five_response_cross_detector_20261013/frozen_models.json"
BASELINES = ("npr", "univfd", "rine4")
GENERATORS = ("GoT", "Infinity", "NOVA", "OmniGen")


def make_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = features(raw)
    wide = raw.pivot(index="id", columns="variant", values="logit").reset_index()
    wide = wide.rename(columns={"original": "z_x", "jpeg": "z_jx", "vae_jpeg": "z_jrx"})
    df = df.merge(wide, on="id", validate="one_to_one")
    df["z_delta_jpeg"] = df.z_jx - df.z_x
    df["z_delta_vae"] = df.z_jrx - df.z_jx
    df["z_relative_position"] = (df.z_x - df.z_jx) / (df.z_jrx - df.z_jx + 1e-8)
    df["z_dual_order"] = ((df.z_jx < df.z_x) & (df.z_x < df.z_jrx)).astype(int)
    df["z_min_margin"] = np.minimum(df.z_x - df.z_jx, df.z_jrx - df.z_x)
    cols = ["s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order",
            "min_margin", "z_x", "z_delta_jpeg", "z_delta_vae", "z_relative_position",
            "z_dual_order", "z_min_margin"]
    if not np.isfinite(df[cols].to_numpy(float)).all():
        raise ValueError("Nonfinite features")
    return df


def fit_score(dev: pd.DataFrame, test: pd.DataFrame, columns: list[str], c: float) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=c, class_weight="balanced", solver="liblinear", max_iter=5000, random_state=20260923
    ))
    model.fit(dev[columns].to_numpy(float), dev.label.to_numpy(int))
    return model.predict_proba(test[columns].to_numpy(float))[:, 1]


def eval_auc(df: pd.DataFrame, score: np.ndarray) -> dict:
    values = {}
    for group in GENERATORS:
        take = df.group.isin(("Real", group)).to_numpy()
        values[group] = float(roc_auc_score(df.label.to_numpy(int)[take], score[take]))
    values["macro"] = float(np.mean(list(values.values())))
    return values


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    rows, audits = [], {}
    cases = {
        "A3_logit": ["z_x", "z_delta_jpeg", "z_delta_vae"],
        "C_full_logit": ["z_x", "z_delta_jpeg", "z_delta_vae", "z_relative_position",
                         "z_dual_order", "z_min_margin"],
        "A3_sigmoid": ["s_x", "delta_jpeg", "delta_vae_matched"],
        "C_full": ["s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin"],
        "C_without_relative": ["s_x", "delta_jpeg", "delta_vae_matched", "dual_order", "min_margin"],
    }
    for baseline in BASELINES:
        pilot_raw = pd.read_csv(DEV / f"{baseline}_pilot.csv", dtype={"id": str, "base_image_id": str})
        confirm_raw = pd.read_csv(DEV / f"{baseline}_confirm.csv", dtype={"id": str, "base_image_id": str})
        test_raw = pd.read_csv(TEST / f"{baseline}_test.csv", dtype={"id": str, "base_image_id": str})
        pilot = make_frame(pilot_raw)
        confirm = make_frame(confirm_raw)
        test = make_frame(test_raw)
        overlap = set(pilot.base_image_id) & set(confirm.base_image_id)
        clean_confirm = confirm[~confirm.base_image_id.isin(overlap)].copy()
        full = pd.concat((pilot, clean_confirm), ignore_index=True)
        if len(pilot) != 400 or len(full) != 2257 or len(overlap) != 126:
            raise ValueError(f"Development audit failed for {baseline}")
        if set(full.base_image_id) & set(test[test.group == "Real"].base_image_id):
            raise ValueError("EvalGEN Real base ID overlaps development")
        if set(test.group) != {"Real", *GENERATORS, "Flux"}:
            raise ValueError("Unexpected test generators")
        audits[baseline] = {"pilot_images": len(pilot), "confirm_after_decontamination": len(clean_confirm),
                            "development_images": len(full), "removed_base_ids": len(overlap),
                            "evalgen_images": len(test)}
        c_frozen = frozen["baselines"][baseline]["models"]["C_full"]["selected_C"]
        # All four feature sets use C=1 and the same dev data in the controlled
        # comparisons. The two extra cases show the effect of development size
        # and the hyperparameter actually selected for the prior frozen C_full.
        setups = [
            ("full", "A3_logit", 1.0),
            ("full", "C_full_logit", 1.0),
            ("full", "A3_sigmoid", 1.0),
            ("full", "C_full", 1.0),
            ("full", "C_without_relative", 1.0),
            ("pilot", "A3_sigmoid", 1.0),
            ("pilot", "C_full", 1.0),
            ("pilot", "C_without_relative", 1.0),
            ("pilot", "A3_sigmoid", c_frozen),
            ("pilot", "C_full", c_frozen),
            ("pilot", "C_without_relative", c_frozen),
        ]
        seen = set()
        for dev_name, method, c in setups:
            key = (dev_name, method, c)
            if key in seen:
                continue
            seen.add(key)
            dev = pilot if dev_name == "pilot" else full
            score = fit_score(dev, test, cases[method], c)
            auc = eval_auc(test, score)
            rows.append({"baseline": baseline, "development": dev_name, "method": method,
                         "C": c, "n_dev": len(dev), **auc})
        # Direct raw-score baselines for context, without a fitted calibration.
        for method, column in (("original_logit", "z_x"), ("original_sigmoid", "s_x")):
            auc = eval_auc(test, test[column].to_numpy(float))
            rows.append({"baseline": baseline, "development": "none", "method": method,
                         "C": np.nan, "n_dev": 0, **auc})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "ablation_metrics.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps({"purpose": "post-hoc causal diagnosis, not new blind validation",
                                                "audits": audits, "cases": cases}, indent=2), encoding="utf-8")
    print(result[["baseline", "development", "method", "C", "macro"]].to_string(index=False))


if __name__ == "__main__":
    main()
