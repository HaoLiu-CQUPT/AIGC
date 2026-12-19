#!/usr/bin/env python3
"""Retrospective EvalGEN evaluation of the frozen six-input C_full models.

No detector inference, fusion fitting, feature selection, or threshold tuning occurs
here. Inputs are the archived three-branch scores and the models frozen in the
AIGCDetectBenchmark five-response experiment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from five_response_cross_detector import apply_model, features


ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "results/unseen_generator_20261008/scores/test"
FROZEN = ROOT / "results/five_response_cross_detector_20261013/frozen_models.json"
OUT = ROOT / "results/five_response_evalgen_20261013"
BASELINES = ("npr", "univfd", "rine4")
GENERATORS = ("GoT", "Infinity", "NOVA", "OmniGen")
NEAR_SEEN = "Flux"
REPEATS = 1000
SEED = 20261013


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def summarize(sub: pd.DataFrame, score: str, pred: str) -> dict:
    y = sub.label.to_numpy(int)
    p = sub[pred].to_numpy(bool)
    return {
        "auc": float(roc_auc_score(y, sub[score].to_numpy(float))),
        "bacc": float(((~p[y == 0]).mean() + p[y == 1].mean()) / 2),
        "real_fpr": float(p[y == 0].mean()),
        "fake_tpr": float(p[y == 1].mean()),
    }


def prepare(baseline: str, frozen: dict) -> tuple[pd.DataFrame, str]:
    path = SCORES / f"{baseline}_test.csv"
    raw = pd.read_csv(path, dtype={"id": str, "base_image_id": str, "content_id": str})
    if raw.baseline.nunique() != 1 or raw.baseline.iloc[0] != baseline:
        raise ValueError(f"Wrong detector in {path}")
    if raw.groupby("id").content_id.nunique().ne(1).any():
        raise ValueError(f"Conflicting content IDs in {path}")
    df = features(raw)
    contents = raw[raw.variant == "original"][["id", "content_id"]]
    df = df.merge(contents, on="id", validate="one_to_one")
    if set(df.group) != {"Real", *GENERATORS, NEAR_SEEN}:
        raise ValueError(f"Unexpected generator set in {path}")
    if df[df.group == "Real"].label.ne(0).any() or df[df.group != "Real"].label.ne(1).any():
        raise ValueError(f"Unexpected labels in {path}")
    if len(df[df.group == "Real"]) != 1990:
        raise ValueError(f"Unexpected Real count in {path}")
    df["raw_sigmoid"] = df.s_x
    df["raw_sigmoid_pred"] = df.s_x >= .5
    for name in ("A_sx", "C_full"):
        df[name], df[f"{name}_pred"] = apply_model(df, frozen["baselines"][baseline]["models"][name])
    return df, sha256(path)


def bootstrap_macro(dfs: dict[str, pd.DataFrame]) -> dict:
    """Paired real-ID/prompt-ID bootstrap, shared across methods and detectors."""
    rng = np.random.default_rng(SEED)
    prepared = {}
    for baseline, df in dfs.items():
        for group in GENERATORS:
            sub = df[df.group.isin(("Real", group))].copy()
            real = sub[sub.label == 0].sort_values("id")
            fake = sub[sub.label == 1].sort_values("id")
            if real.content_id.nunique() != len(real) or fake.content_id.nunique() != 553:
                raise ValueError(f"Unexpected bootstrap groups for {baseline}/{group}")
            prepared[baseline, group] = (real, fake)

    results = {baseline: np.empty((REPEATS, 2)) for baseline in BASELINES}
    # Every family shares the same Real sample. Prompts are resampled by their
    # content IDs, preserving the twenty generated images within each prompt.
    real_ids = prepared[BASELINES[0], GENERATORS[0]][0].content_id.to_numpy()
    real_index = {key: i for i, key in enumerate(real_ids)}
    prompt_ids = {group: np.sort(prepared[BASELINES[0], group][1].content_id.unique())
                  for group in GENERATORS}
    prompt_index = {group: {key: i for i, key in enumerate(ids)}
                    for group, ids in prompt_ids.items()}
    arrays = {}
    for baseline in BASELINES:
        for group in GENERATORS:
            real, fake = prepared[baseline, group]
            if set(real.content_id) != set(real_ids) or set(fake.content_id) != set(prompt_ids[group]):
                raise ValueError(f"Content mismatch for {baseline}/{group}")
            sub = pd.concat((real, fake), ignore_index=True)
            r_idx = np.array([real_index[x] for x in real.content_id], dtype=int)
            f_idx = np.array([prompt_index[group][x] for x in fake.content_id], dtype=int)
            arrays[baseline, group] = (sub.label.to_numpy(int), sub.raw_sigmoid.to_numpy(float),
                                       sub.A_sx.to_numpy(float), sub.C_full.to_numpy(float), r_idx, f_idx)

    # For each resample, weighted AUC uses sample weights instead of expanding
    # repeated prompts/images. The same weights are applied to both methods.
    for iteration in range(REPEATS):
        real_draw = rng.multinomial(len(real_ids), np.full(len(real_ids), 1 / len(real_ids)))
        fake_draws = {group: rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))
                      for group, ids in prompt_ids.items()}
        for baseline in BASELINES:
            deltas = []
            for group in GENERATORS:
                y, raw, asx, full, r_idx, f_idx = arrays[baseline, group]
                weight = np.r_[real_draw[r_idx], fake_draws[group][f_idx]]
                auc_full = roc_auc_score(y, full, sample_weight=weight)
                deltas.append((auc_full - roc_auc_score(y, raw, sample_weight=weight),
                               auc_full - roc_auc_score(y, asx, sample_weight=weight)))
            results[baseline][iteration] = np.mean(deltas, axis=0)
    return {baseline: {
        "delta_auc_C_full_minus_raw_95ci": np.quantile(result[:, 0], [.025, .975]).tolist(),
        "delta_auc_C_full_minus_A_sx_95ci": np.quantile(result[:, 1], [.025, .975]).tolist(),
        "repeats": REPEATS,
    } for baseline, result in results.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if tuple(frozen["protocol"]["features"]) != (
        "s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin"
    ):
        raise ValueError("Frozen model is not five-response C_full")
    dfs, hashes, rows = {}, {}, []
    for baseline in BASELINES:
        df, hashes[baseline] = prepare(baseline, frozen)
        dfs[baseline] = df
        for group in (*GENERATORS, NEAR_SEEN):
            sub = df[df.group.isin(("Real", group))]
            stats = {name: summarize(sub, name, f"{name}_pred")
                     for name in ("raw_sigmoid", "A_sx", "C_full")}
            for name, item in stats.items():
                rows.append({"baseline": baseline, "generator": group,
                             "scope": "strict_unseen" if group in GENERATORS else "near_seen",
                             "n_real": int((sub.label == 0).sum()),
                             "n_fake": int((sub.label == 1).sum()),
                             "method": name, **item})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    ci = bootstrap_macro(dfs)
    summary = {"protocol": {
        "development": "Original DDA-COCO pilot; frozen fit from five_response_cross_detector_20261013",
        "test": "EvalGEN four strict-unseen families; Flux near-seen separate",
        "comparison": "C_full versus original detector sigmoid fake score",
        "metric": "Equal-family macro AUC; Real FPR uses frozen development thresholds",
        "status": "Retrospective: EvalGEN was previously analyzed for A3_full, but not used to fit C_full",
        "bootstrap": "1000 paired iterations; Real image IDs and fake prompt IDs sampled as groups",
    }, "frozen_models_sha256": sha256(FROZEN), "score_files_sha256": hashes, "results": {}}
    for baseline in BASELINES:
        main_rows = table[(table.baseline == baseline) & table.generator.isin(GENERATORS)]
        macro = {name: {metric: float(main_rows[main_rows.method == name][metric].mean())
                        for metric in ("auc", "bacc", "real_fpr", "fake_tpr")}
                 for name in ("raw_sigmoid", "A_sx", "C_full")}
        macro["delta_auc_C_full_minus_raw"] = macro["C_full"]["auc"] - macro["raw_sigmoid"]["auc"]
        macro["delta_auc_C_full_minus_A_sx"] = macro["C_full"]["auc"] - macro["A_sx"]["auc"]
        macro["delta_bacc_C_full_minus_A_sx"] = macro["C_full"]["bacc"] - macro["A_sx"]["bacc"]
        summary["results"][baseline] = {"strict_unseen_equal_family_macro": macro, **ci[baseline]}
    (OUT / "evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for baseline in BASELINES:
        print(baseline, summary["results"][baseline])


if __name__ == "__main__":
    main()
