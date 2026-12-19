#!/usr/bin/env python3
"""Paired seven-group macro intervals for frozen DDA C_full on AIGC pilot."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aigc_benchmark_cfull_audit import apply_model, build_features
from five_response_cross_detector import paired_macro_bootstrap


ROOT = Path(__file__).resolve().parent / "results/aigc_classic_20261010"


def main() -> None:
    selection = pd.read_csv(ROOT / "selection.csv", dtype={"id": str})
    output = {}
    for checkpoint in ("author", "reproduced"):
        raw = pd.read_csv(ROOT / "scores" / f"dda_{checkpoint}.csv", dtype={"id": str})
        df = build_features(selection, raw).merge(selection[["id", "sha256"]], on="id", validate="one_to_one")
        spec = json.loads((ROOT / "dda_models" / f"{checkpoint}__main__C_full.json").read_text(encoding="utf-8"))
        df["raw_sigmoid"] = df.s_x
        df["raw_sigmoid_pred"] = df.s_x >= .5
        df["C_full"], df["C_full_pred"] = apply_model(df, spec)
        output[checkpoint] = paired_macro_bootstrap(df)
    path = ROOT / "dda_cfull_macro_bootstrap.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
