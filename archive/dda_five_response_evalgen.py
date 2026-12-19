#!/usr/bin/env python3
"""Evaluate frozen DDA five-response models on the EvalGEN strict families.

The two DDA checkpoints are scored separately. Branch inference is performed
remotely with aigc_benchmark_dda_score.py; this script only audits and evaluates
the downloaded score shards, without fitting or selecting a model on EvalGEN.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aigc_benchmark_dda_evaluate import predict


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/unseen_generator_20261008/inputs/test/branch_manifest.csv"
MODELS = ROOT / "results/aigc_classic_20261010/dda_models"
OUT = ROOT / "results/dda_five_response_evalgen_20261013"
CHECKPOINTS = ("author", "reproduced")
FAMILIES = ("GoT", "Infinity", "NOVA", "OmniGen")
FEATURES = ("s_x", "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin")
REPEATS = 1000
SEED = 20261013


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_checkpoint(checkpoint: str, selected: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    shards = [OUT / "scores" / f"{checkpoint}_part{i}.csv" for i in range(4)]
    raw = pd.concat((pd.read_csv(path, dtype={"id": str}) for path in shards), ignore_index=True)
    expected_ids = set(selected.id)
    if len(raw) != len(selected) * 3 or raw.duplicated(["id", "variant"]).any():
        raise ValueError(f"Incomplete or duplicated branch scores: {checkpoint}")
    if set(raw.id) != expected_ids or set(raw.variant) != {"original", "jpeg", "vae_jpeg"}:
        raise ValueError(f"Wrong image IDs or branches: {checkpoint}")
    if raw.checkpoint.nunique() != 1 or raw.checkpoint.iloc[0] != checkpoint:
        raise ValueError(f"Wrong DDA checkpoint in scores: {checkpoint}")
    meta = raw.groupby("id").agg(group=("group", "first"), label=("label", "first"),
                                  n_group=("group", "nunique"), n_label=("label", "nunique"),
                                  n_branch=("variant", "nunique")).reset_index()
    if (meta.n_group.ne(1) | meta.n_label.ne(1) | meta.n_branch.ne(3)).any():
        raise ValueError(f"Conflicting branch metadata: {checkpoint}")
    check = selected[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
    if not meta[["id", "group", "label"]].sort_values("id").reset_index(drop=True).equals(check):
        raise ValueError(f"Score labels or groups differ from frozen manifest: {checkpoint}")
    wide = raw.pivot(index="id", columns="variant", values="fake_score").reset_index()
    df = selected[["id", "content_id", "group", "label"]].merge(wide, on="id", validate="one_to_one")
    df["s_x"], df["s_jx"], df["s_jrx"] = df.original, df.jpeg, df.vae_jpeg
    df["delta_jpeg"] = df.s_jx - df.s_x
    df["delta_vae_matched"] = df.s_jrx - df.s_jx
    df["relative_position"] = (df.s_x - df.s_jx) / (df.s_jrx - df.s_jx + 1e-8)
    df["dual_order"] = ((df.s_jx < df.s_x) & (df.s_x < df.s_jrx)).astype(int)
    df["min_margin"] = np.minimum(df.s_x - df.s_jx, df.s_jrx - df.s_x)
    if not np.isfinite(df[list(FEATURES)].to_numpy(float)).all():
        raise ValueError(f"Non-finite DDA features: {checkpoint}")
    df["raw_sigmoid"] = df.s_x
    df["raw_sigmoid_pred"] = df.s_x >= .5
    model_hashes = {}
    for name, required in (("A_sx", ["s_x"]), ("C_full", list(FEATURES))):
        path = MODELS / f"{checkpoint}__main__{name}.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec["checkpoint"] != checkpoint or spec["name"] != name or spec["features"] != required:
            raise ValueError(f"Wrong frozen model definition: {checkpoint}/{name}")
        df[name], df[f"{name}_pred"] = predict(df, spec)
        model_hashes[name] = sha256(path)
    df = df.sort_values("id").reset_index(drop=True)
    df.to_csv(OUT / f"{checkpoint}_predictions.csv", index=False)
    return df, {"score_shards_sha256": {path.name: sha256(path) for path in shards},
                "frozen_models_sha256": model_hashes}


def metrics(df: pd.DataFrame, method: str) -> dict:
    y = df.label.to_numpy(int)
    score = df[method].to_numpy(float)
    pred = df[f"{method}_pred"].to_numpy(bool)
    real, fake = y == 0, y == 1
    return {"auc": float(roc_auc_score(y, score)),
            "bacc": float(((~pred[real]).mean() + pred[fake].mean()) / 2),
            "real_fpr": float(pred[real].mean()), "fake_tpr": float(pred[fake].mean())}


def bootstrap(dfs: dict[str, pd.DataFrame]) -> dict:
    rng = np.random.default_rng(SEED)
    real_ids = np.sort(dfs[CHECKPOINTS[0]].loc[lambda x: x.group == "Real", "content_id"].unique())
    prompt_ids = {family: np.sort(dfs[CHECKPOINTS[0]].loc[lambda x: x.group == family, "content_id"].unique())
                  for family in FAMILIES}
    if len(real_ids) != 1990 or any(len(ids) != 553 for ids in prompt_ids.values()):
        raise ValueError("Unexpected Real or prompt bootstrap groups")
    arrays = {}
    for checkpoint, df in dfs.items():
        for family in FAMILIES:
            sub = df[df.group.isin(("Real", family))]
            real = sub[sub.label == 0]
            fake = sub[sub.label == 1]
            if set(real.content_id) != set(real_ids) or set(fake.content_id) != set(prompt_ids[family]):
                raise ValueError(f"Content mismatch: {checkpoint}/{family}")
            r_index = pd.Index(real_ids).get_indexer(real.content_id)
            f_index = pd.Index(prompt_ids[family]).get_indexer(fake.content_id)
            ordered = pd.concat((real, fake), ignore_index=True)
            arrays[checkpoint, family] = (
                ordered.label.to_numpy(int), ordered.raw_sigmoid.to_numpy(float),
                ordered.C_full.to_numpy(float), np.r_[r_index, f_index])
    draws = {checkpoint: np.empty(REPEATS) for checkpoint in CHECKPOINTS}
    for iteration in range(REPEATS):
        real_counts = rng.multinomial(len(real_ids), np.full(len(real_ids), 1 / len(real_ids)))
        fake_counts = {family: rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))
                       for family, ids in prompt_ids.items()}
        for checkpoint in CHECKPOINTS:
            deltas = []
            for family in FAMILIES:
                y, raw, full, index = arrays[checkpoint, family]
                weights = np.r_[real_counts, fake_counts[family]][index]
                deltas.append(roc_auc_score(y, full, sample_weight=weights)
                              - roc_auc_score(y, raw, sample_weight=weights))
            draws[checkpoint][iteration] = np.mean(deltas)
    return {checkpoint: np.quantile(values, [.025, .975]).tolist()
            for checkpoint, values in draws.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(SOURCE, dtype={"id": str, "content_id": str})
    selected = manifest[manifest.group.isin(("Real", *FAMILIES))].copy()
    if len(selected) != 46228 or selected.id.duplicated().any():
        raise ValueError("Unexpected frozen EvalGEN selection")
    dfs, provenance, rows = {}, {}, []
    for checkpoint in CHECKPOINTS:
        df, provenance[checkpoint] = load_checkpoint(checkpoint, selected)
        dfs[checkpoint] = df
        for family in FAMILIES:
            pair = df[df.group.isin(("Real", family))]
            for method in ("raw_sigmoid", "A_sx", "C_full"):
                rows.append({"checkpoint": checkpoint, "family": family, "method": method,
                             "n_real": int((pair.label == 0).sum()), "n_fake": int((pair.label == 1).sum()),
                             **metrics(pair, method)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    ci = bootstrap(dfs)
    summary = {"protocol": {"test": "EvalGEN GoT/Infinity/NOVA/OmniGen strict families",
                            "development": "Original DDA-COCO pilot, frozen A_sx and five-response C_full",
                            "n_real": 1990, "n_fake": 44238,
                            "macro": "four-family equal-weight mean",
                            "bootstrap": "1000 paired Real-ID and prompt-ID cluster resamples",
                            "status": "retrospective; EvalGEN was previously examined"},
               "manifest_sha256": sha256(SOURCE), "checkpoints": {}}
    for checkpoint in CHECKPOINTS:
        part = table[table.checkpoint == checkpoint]
        macro = {method: {metric: float(part[part.method == method][metric].mean())
                          for metric in ("auc", "bacc", "real_fpr", "fake_tpr")}
                 for method in ("raw_sigmoid", "A_sx", "C_full")}
        macro["delta_auc_C_full_minus_raw"] = macro["C_full"]["auc"] - macro["raw_sigmoid"]["auc"]
        summary["checkpoints"][checkpoint] = {**provenance[checkpoint], "macro": macro,
                                               "delta_auc_95ci": ci[checkpoint]}
    (OUT / "evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for checkpoint, result in summary["checkpoints"].items():
        print(checkpoint, result["macro"], "delta_auc_95ci", result["delta_auc_95ci"])


if __name__ == "__main__":
    main()
