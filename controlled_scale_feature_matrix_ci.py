#!/usr/bin/env python3
"""Paired confidence intervals for the retrospective 2x2 controlled matrix."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from controlled_scale_feature_matrix import (
    AIGC_GROUPS, BASELINES, COCO_GROUPS, CONTRASTS, EVALGEN_GROUPS,
    METHODS, OUT, SEED, pair,
)


@dataclass
class RankedScore:
    sorted_y: np.ndarray
    order: np.ndarray
    starts: np.ndarray

    @classmethod
    def build(cls, y: np.ndarray, score: np.ndarray) -> "RankedScore":
        order = np.argsort(score, kind="mergesort")
        values = score[order]
        starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
        return cls(y[order], order, starts)

    def auc(self, weights: np.ndarray) -> float:
        sorted_weights = weights[self.order]
        positive = np.add.reduceat(sorted_weights * self.sorted_y, self.starts)
        negative = np.add.reduceat(sorted_weights * (1 - self.sorted_y), self.starts)
        total_positive, total_negative = positive.sum(), negative.sum()
        if not total_positive or not total_negative:
            raise ValueError("Bootstrap draw lost a class")
        neg_before = np.cumsum(negative) - negative
        return float(np.dot(positive, neg_before + negative / 2) /
                     (total_positive * total_negative))


def prepare() -> tuple[dict, dict, dict]:
    scopes = {"coco": COCO_GROUPS, "evalgen": EVALGEN_GROUPS, "aigc": AIGC_GROUPS}
    data, maps, anchors = {}, {}, {}
    for dataset, groups in scopes.items():
        for group in groups:
            for baseline in BASELINES:
                path = OUT / "predictions" / f"{baseline}_{dataset}.csv.gz"
                frame = pd.read_csv(path, dtype={"id": str, "base_image_id": str, "content_id": str})
                sub = pair(frame, dataset, group).sort_values("id").reset_index(drop=True)
                y = sub.label.to_numpy(int)
                data[dataset, group, baseline] = {
                    method: RankedScore.build(y, sub[method].to_numpy(float)) for method in METHODS}
                if baseline == BASELINES[0]:
                    anchors[dataset, group] = sub[["id", "base_image_id", "label"] +
                                                  (["content_id"] if "content_id" in sub else [])]
                else:
                    expected = anchors[dataset, group]
                    if not np.array_equal(sub.id.to_numpy(), expected.id.to_numpy()) or not np.array_equal(y, expected.label.to_numpy(int)):
                        raise ValueError(f"Cross-detector sample mismatch: {dataset}/{group}")
    # Bootstrap units are pre-indexed once; all four methods and all three
    # detectors then receive exactly the same resample weights.
    coco_ids = np.sort(anchors["coco", COCO_GROUPS[0]].base_image_id.unique())
    if len(coco_ids) != 1000:
        raise ValueError("Unexpected COCO base ID count")
    maps["coco_ids"] = coco_ids
    for group in COCO_GROUPS:
        frame = anchors["coco", group]
        if set(frame.base_image_id) != set(coco_ids):
            raise ValueError("COCO group ID mismatch")
        maps["coco", group] = np.searchsorted(coco_ids, frame.base_image_id.to_numpy())
    real_ids = np.sort(anchors["evalgen", EVALGEN_GROUPS[0]]
                       .query("label == 0").content_id.unique())
    if len(real_ids) != 1990:
        raise ValueError("Unexpected EvalGEN Real ID count")
    maps["evalgen_real_ids"] = real_ids
    for group in EVALGEN_GROUPS:
        frame = anchors["evalgen", group]
        prompt_ids = np.sort(frame.query("label == 1").content_id.unique())
        if len(prompt_ids) != 553:
            raise ValueError("Unexpected EvalGEN prompt count")
        r = frame.label.eq(0).to_numpy()
        idx = np.empty(len(frame), int)
        idx[r] = np.searchsorted(real_ids, frame.loc[r, "content_id"])
        idx[~r] = np.searchsorted(prompt_ids, frame.loc[~r, "content_id"])
        maps["evalgen", group] = (r, idx, prompt_ids)
    for group in AIGC_GROUPS:
        frame = anchors["aigc", group]
        y = frame.label.to_numpy(int)
        if len(frame) != 200 or (y == 0).sum() != 100 or (y == 1).sum() != 100:
            raise ValueError("AIGC group size mismatch")
        maps["aigc", group] = y
    return data, maps, scopes


def validate_auc(data: dict) -> None:
    rng = np.random.default_rng(SEED)
    for key, methods in data.items():
        for name, ranked in methods.items():
            count = len(ranked.order)
            weights = rng.integers(0, 4, size=count).astype(float)
            y = np.empty(count, int)
            y[ranked.order] = ranked.sorted_y
            score = np.empty(count, float)
            # Scores are reconstructed as tie-group indices; exact values do
            # not matter for AUC as long as order and ties are unchanged.
            sorted_score = np.repeat(np.arange(len(ranked.starts)),
                                     np.diff(np.r_[ranked.starts, count]))
            score[ranked.order] = sorted_score
            actual = ranked.auc(weights)
            expected = roc_auc_score(y, score, sample_weight=weights)
            if not np.isclose(actual, expected, atol=1e-12):
                raise ValueError(f"Weighted AUC mismatch: {key}/{name} {actual} {expected}")


def main(repeats: int) -> None:
    if repeats < 1:
        raise ValueError("Positive repeat count required")
    data, maps, scopes = prepare()
    validate_auc(data)
    rng = np.random.default_rng(SEED)
    results = {(baseline, dataset): np.empty((repeats, len(CONTRASTS)))
               for baseline in BASELINES for dataset in scopes}
    contrasts = list(CONTRASTS)
    for iteration in range(repeats):
        coco_draw = rng.multinomial(1000, np.full(1000, .001))
        eval_real = rng.multinomial(1990, np.full(1990, 1 / 1990))
        eval_fake = {group: rng.multinomial(553, np.full(553, 1 / 553))
                     for group in EVALGEN_GROUPS}
        aigc_draw = {group: (rng.multinomial(100, np.full(100, .01)),
                             rng.multinomial(100, np.full(100, .01)))
                     for group in AIGC_GROUPS}
        for dataset, groups in scopes.items():
            for baseline in BASELINES:
                group_deltas = np.empty((len(groups), len(CONTRASTS)))
                for j, group in enumerate(groups):
                    if dataset == "coco":
                        weight = coco_draw[maps["coco", group]]
                    elif dataset == "evalgen":
                        real_mask, idx, _ = maps["evalgen", group]
                        weight = np.empty(len(idx), int)
                        weight[real_mask] = eval_real[idx[real_mask]]
                        weight[~real_mask] = eval_fake[group][idx[~real_mask]]
                    else:
                        label = maps["aigc", group]
                        real, fake = aigc_draw[group]
                        weight = np.empty(len(label), int)
                        weight[label == 0] = real
                        weight[label == 1] = fake
                    auc = {method: data[dataset, group, baseline][method].auc(weight)
                           for method in METHODS}
                    group_deltas[j] = [auc[CONTRASTS[name][1]] - auc[CONTRASTS[name][0]]
                                       for name in contrasts]
                results[baseline, dataset][iteration] = group_deltas.mean(axis=0)
        if (iteration + 1) % 100 == 0:
            print(f"bootstrap {iteration + 1}/{repeats}", flush=True)
    result = {"protocol": {
        "repeats": repeats, "seed": SEED, "paired": "same units for all detectors and methods",
        "coco": "1000 base IDs sampled with Real and three fakes paired",
        "evalgen": "shared 1990 Real IDs and 553 prompt IDs per generator sampled as groups",
        "aigc": "100 Real and 100 Fake per generator sampled separately",
        "status": "descriptive retrospective CIs; no correction for prior test-set viewing",
        "contrast_order": contrasts}, "results": {}}
    for baseline in BASELINES:
        result["results"][baseline] = {}
        for dataset in scopes:
            values = results[baseline, dataset]
            result["results"][baseline][dataset] = {
                contrasts[j]: {"mean": float(values[:, j].mean()),
                               "ci95": np.quantile(values[:, j], [.025, .975]).tolist()}
                for j in range(len(contrasts))}
    (OUT / "paired_bootstrap_ci.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print("wrote", OUT / "paired_bootstrap_ci.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1000)
    main(parser.parse_args().repeats)
