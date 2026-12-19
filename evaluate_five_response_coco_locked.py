#!/usr/bin/env python3
"""Evaluate previously frozen C_full fusion on archived COCO locked scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from five_response_cross_detector import apply_model, features


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/five_response_coco_locked_20261013"
FROZEN = ROOT / "results/five_response_cross_detector_20261013/frozen_models.json"
DEV = ROOT / "results/unseen_generator_20261008/scores/development"
BASELINES = ("npr", "univfd", "rine4")
FAKES = ("SD2.1", "SD3.5", "FLUX.1")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stats(frame: pd.DataFrame, score: str, pred: str) -> dict:
    y = frame.label.to_numpy(int)
    p = frame[pred].to_numpy(bool)
    return {"auc": float(roc_auc_score(y, frame[score])),
            "bacc": float(((~p[y == 0]).mean() + p[y == 1].mean()) / 2),
            "real_fpr": float(p[y == 0].mean()), "fake_tpr": float(p[y == 1].mean())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if frozen["protocol"]["features"] != ["s_x", "delta_jpeg", "delta_vae_matched",
                                               "relative_position", "dual_order", "min_margin"]:
        raise ValueError("Wrong frozen fusion definition")
    output = {"protocol": "Archived COCO locked scores; frozen 400-image pilot C_full and A_sx fits",
              "status": "retrospective completion of missing same-dataset comparison",
              "frozen_models_sha256": digest(FROZEN), "bootstrap": "2000 paired base-ID resamples",
              "baselines": {}}
    all_frames = {}
    for baseline in BASELINES:
        score_path = OUT / "scores" / f"{baseline}_locked.csv"
        raw = pd.read_csv(score_path, dtype={"id": str, "base_image_id": str})
        if len(raw) != 12000 or set(raw.variant) != {"original", "jpeg", "vae_jpeg"}:
            raise ValueError(f"Incomplete three branches for {baseline}")
        if raw.baseline.nunique() != 1 or raw.baseline.iloc[0] != baseline or set(raw.split) != {"locked"}:
            raise ValueError(f"Wrong archived scores for {baseline}")
        frame = features(raw)
        if len(frame) != 4000 or frame.groupby("group").size().to_dict() != {
            group: 1000 for group in ("Real", *FAKES)}:
            raise ValueError(f"Unexpected COCO locked test set for {baseline}")
        by_id = frame.groupby("base_image_id").agg(n=("id", "size"), groups=("group", "nunique"))
        if len(by_id) != 1000 or by_id.n.ne(4).any() or by_id.groups.ne(4).any():
            raise ValueError(f"Broken base-ID pairing for {baseline}")
        pilot = pd.read_csv(DEV / f"{baseline}_pilot.csv", usecols=["base_image_id"],
                            dtype={"base_image_id": str})
        if set(frame.base_image_id) & set(pilot.base_image_id):
            raise ValueError(f"Pilot/locked ID overlap for {baseline}")
        if digest(DEV / f"{baseline}_pilot.csv") != frozen["baselines"][baseline]["development_scores_sha256"]:
            raise ValueError(f"Pilot file changed for {baseline}")
        frame["raw_sigmoid"] = frame.s_x
        frame["raw_sigmoid_pred"] = frame.s_x >= .5
        for method in ("A_sx", "C_full"):
            frame[method], frame[f"{method}_pred"] = apply_model(
                frame, frozen["baselines"][baseline]["models"][method])
        frame["raw_logit_pred"] = frame.raw_logit >= 0
        overall = {method: stats(frame, method, f"{method}_pred") for method in
                   ("raw_sigmoid", "raw_logit", "A_sx", "C_full")}
        groups = {}
        for group in FAKES:
            subset = frame[frame.group.isin(("Real", group))]
            groups[group] = {method: stats(subset, method, f"{method}_pred") for method in
                             ("raw_sigmoid", "raw_logit", "A_sx", "C_full")}
        output["baselines"][baseline] = {
            "score_file_sha256": digest(score_path), "n_images": len(frame),
            "n_base_ids": len(by_id), "overall": overall, "by_generator": groups,
            "delta_auc_C_full_minus_raw_sigmoid": overall["C_full"]["auc"] - overall["raw_sigmoid"]["auc"],
            "delta_auc_C_full_minus_A_sx": overall["C_full"]["auc"] - overall["A_sx"]["auc"],
        }
        frame[["id", "base_image_id", "group", "label", "s_x", "s_jx", "s_jrx",
               "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order",
               "min_margin", "raw_logit", "raw_sigmoid", "A_sx", "C_full"]].to_csv(
                   OUT / f"{baseline}_predictions.csv", index=False)
        all_frames[baseline] = frame
    # Every detector sees the same 1000 base IDs; draw once for a paired CI.
    ids = np.sort(all_frames[BASELINES[0]].base_image_id.unique())
    if any(not np.array_equal(ids, np.sort(all_frames[b].base_image_id.unique())) for b in BASELINES):
        raise ValueError("Detector test IDs differ")
    rng = np.random.default_rng(20261013)
    draws = [rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids))) for _ in range(2000)]
    for baseline in BASELINES:
        frame = all_frames[baseline]
        ix = np.searchsorted(ids, frame.base_image_id.to_numpy())
        y = frame.label.to_numpy(int)
        raw, asx, full = (frame[c].to_numpy(float) for c in ("raw_sigmoid", "A_sx", "C_full"))
        delta = np.empty((len(draws), 2))
        for j, draw in enumerate(draws):
            weight = draw[ix]
            score = roc_auc_score(y, full, sample_weight=weight)
            delta[j] = (score - roc_auc_score(y, raw, sample_weight=weight),
                        score - roc_auc_score(y, asx, sample_weight=weight))
        output["baselines"][baseline]["paired_base_id_bootstrap"] = {
            "C_full_minus_raw_sigmoid_95ci": np.quantile(delta[:, 0], [.025, .975]).tolist(),
            "C_full_minus_A_sx_95ci": np.quantile(delta[:, 1], [.025, .975]).tolist(),
        }
    (OUT / "evaluation.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    for baseline, result in output["baselines"].items():
        print(baseline, "raw", result["overall"]["raw_sigmoid"]["auc"],
              "A_sx", result["overall"]["A_sx"]["auc"],
              "C_full", result["overall"]["C_full"]["auc"],
              "delta", result["delta_auc_C_full_minus_raw_sigmoid"],
              "CI", result["paired_base_id_bootstrap"]["C_full_minus_raw_sigmoid_95ci"])


if __name__ == "__main__":
    main()
