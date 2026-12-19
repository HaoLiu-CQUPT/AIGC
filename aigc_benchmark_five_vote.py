#!/usr/bin/env python3
"""Apply the previously frozen DDA five-vote rules to benchmark pilot scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aigc_benchmark_evaluate import bootstrap_delta, digest, metrics

FEATURES = ("delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin")


def cast_vote(values: np.ndarray, rule: dict) -> np.ndarray:
    if rule["kind"] == "boolean":
        return values == rule["fake_when"]
    if rule["direction"] == "ge":
        return values >= rule["threshold"]
    return values < rule["threshold"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--rules", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    root = args.root.resolve()
    selection = pd.read_csv(root / "selection.csv", dtype={"id": str})
    rules = json.loads(args.rules.read_text(encoding="utf-8"))["rules"]
    out = {"pilot": True, "rules_sha256": digest(args.rules), "checkpoints": {}}
    for checkpoint in ("author", "reproduced"):
        raw = pd.read_csv(root / "scores" / f"dda_{checkpoint}.csv", dtype={"id": str})
        if len(raw) != 4800 or raw.duplicated(["id", "variant"]).any():
            raise ValueError("Incomplete DDA scores")
        frame = raw.pivot(index="id", columns="variant", values="fake_score").reset_index()
        frame = selection[["id", "group", "label", "sha256"]].merge(frame, on="id", validate="one_to_one")
        sx, sj, sjr = (frame[column].to_numpy(float) for column in ("original", "jpeg", "vae_jpeg"))
        frame["delta_jpeg"] = sj - sx
        frame["delta_vae_matched"] = sjr - sj
        frame["relative_position"] = (sx - sj) / (sjr - sj + 1e-8)
        frame["dual_order"] = ((sj < sx) & (sx < sjr)).astype(int)
        frame["min_margin"] = np.minimum(sx - sj, sjr - sx)
        if not np.isfinite(frame[list(FEATURES)].to_numpy(float)).all():
            raise ValueError("Non-finite vote feature")
        votes = np.stack([cast_vote(frame[name].to_numpy(float), rules[checkpoint][name]) for name in FEATURES], axis=1)
        frame["A0_original"] = sx
        frame["A0_pred"] = sx >= .5
        frame["A3_full"] = votes.sum(axis=1).astype(float)
        frame["A3_pred"] = frame.A3_full >= 3
        groups = {}
        for group in selection.group.unique():
            sub = frame[frame.group == group].reset_index(drop=True)
            y = sub.label.to_numpy(int)
            old = metrics(y, sub.A0_original.to_numpy(float), sub.A0_pred.to_numpy(bool))
            new = metrics(y, sub.A3_full.to_numpy(float), sub.A3_pred.to_numpy(bool))
            groups[group] = {"raw_DDA_0p5": old, "five_vote": new,
                             "vote_minus_raw_auc": new["auc"] - old["auc"],
                             "vote_minus_raw_balanced_accuracy": new["balanced_accuracy"] - old["balanced_accuracy"],
                             **bootstrap_delta(sub, args.bootstrap)}
        others = [item for group, item in groups.items() if group != "progan"]
        out["checkpoints"][checkpoint] = {
            "groups": groups,
            "non_progan_equal_group_macro": {
                "raw_auc": float(np.mean([item["raw_DDA_0p5"]["auc"] for item in others])),
                "vote_auc": float(np.mean([item["five_vote"]["auc"] for item in others])),
                "vote_minus_raw_auc": float(np.mean([item["vote_minus_raw_auc"] for item in others])),
                "raw_balanced_accuracy": float(np.mean([item["raw_DDA_0p5"]["balanced_accuracy"] for item in others])),
                "vote_balanced_accuracy": float(np.mean([item["five_vote"]["balanced_accuracy"] for item in others])),
                "raw_real_fpr": float(np.mean([item["raw_DDA_0p5"]["real_fpr"] for item in others])),
                "vote_real_fpr": float(np.mean([item["five_vote"]["real_fpr"] for item in others])),
            },
        }
    path = root / "five_vote_pilot_evaluation.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v["non_progan_equal_group_macro"] for k, v in out["checkpoints"].items()}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
