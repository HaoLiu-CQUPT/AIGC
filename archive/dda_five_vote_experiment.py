#!/usr/bin/env python3
"""Retrospective DDA-only comparison of five equal votes and existing classifiers.

All five one-feature rules are fitted on the existing pilot split. The fixed
rules are then evaluated on disjoint confirm and locked splits. Existing DDA
and logistic-regression predictions are read, never retrained here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    roc_auc_score,
)


FEATURES = (
    "delta_jpeg", "delta_vae_matched", "relative_position", "dual_order", "min_margin"
)
CHECKPOINTS = ("author", "reproduced")
SPLITS = ("confirm", "locked")
SEED = 20261010


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_features(df, label):
    required = {"id", "base_image_id", "group", "label", "s_x", "s_jx", "s_jrx", *FEATURES}
    missing = required - set(df)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    if df.id.duplicated().any() or df.label.isna().any():
        raise ValueError(f"{label}: duplicate ID or missing label")
    if not np.array_equal(df.label.to_numpy(int), (df.group != "Real").to_numpy(int)):
        raise ValueError(f"{label}: expected Real=0 and generated=1")
    values = df[["s_x", "s_jx", "s_jrx", *FEATURES]].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: nonfinite score or feature")
    sx, sj, sjr = (df[name].to_numpy(float) for name in ("s_x", "s_jx", "s_jrx"))
    expected = {
        "delta_jpeg": sj - sx,
        "delta_vae_matched": sjr - sj,
        "relative_position": (sx - sj) / (sjr - sj + 1e-8),
        "dual_order": (sj < sx) & (sx < sjr),
        "min_margin": np.minimum(sx - sj, sjr - sx),
    }
    for name, value in expected.items():
        if not np.allclose(df[name].to_numpy(float), value, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{label}: inconsistent {name}")


def fit_one_rule(values, labels, name):
    """Pick a one-dimensional threshold and direction by pilot balanced accuracy."""
    x = np.asarray(values, float)
    y = np.asarray(labels, int)
    if name == "dual_order":
        choices = [(balanced_accuracy_score(y, x == bit), bit) for bit in (0, 1)]
        _, fake_when = max(choices, key=lambda item: (item[0], item[1]))
        return {"feature": name, "kind": "boolean", "fake_when": fake_when,
                "pilot_balanced_accuracy": float(max(item[0] for item in choices))}
    unique = np.unique(x)
    if len(unique) < 2:
        raise ValueError(f"{name}: cannot fit threshold to a constant feature")
    candidates = unique[:-1] + (unique[1:] - unique[:-1]) / 2
    scored = []
    for direction in ("ge", "lt"):
        for threshold in candidates:
            vote = x >= threshold if direction == "ge" else x < threshold
            scored.append((balanced_accuracy_score(y, vote), direction, float(threshold)))
    best = max(item[0] for item in scored)
    tied = [item for item in scored if np.isclose(item[0], best, rtol=0, atol=1e-12)]
    # Prefer a threshold near the pilot median, then a fixed direction.
    _, direction, threshold = min(
        tied, key=lambda item: (abs(item[2] - np.median(x)), item[1] != "ge", item[2])
    )
    return {"feature": name, "kind": "threshold", "direction": direction,
            "threshold": threshold, "pilot_balanced_accuracy": float(best)}


def cast_vote(values, rule):
    x = np.asarray(values, float)
    if rule["kind"] == "boolean":
        return (x == rule["fake_when"]).astype(int)
    return (x >= rule["threshold"] if rule["direction"] == "ge"
            else x < rule["threshold"]).astype(int)


def metrics(y, score, prediction):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    prediction = np.asarray(prediction, int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": f1_score(y, prediction, zero_division=0),
        "mcc": matthews_corrcoef(y, prediction),
        "real_fpr": fp / (tn + fp) if tn + fp else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def grouped_bootstrap(df, models, n=1000):
    """Paired intervals, resampling each COCO base ID with all four sources."""
    rng = np.random.default_rng(SEED)
    blocks = list(df.groupby("base_image_id", sort=False).indices.values())
    y = df.label.to_numpy(int)
    keys = ("roc_auc", "accuracy", "balanced_accuracy", "real_fpr")
    samples = {name: {key: [] for key in keys} for name in models}
    pairs = (("five_vote", "raw_DDA"), ("five_vote", "A_sx"),
             ("five_vote", "B_response"), ("five_vote", "C_full"), ("C_full", "A_sx"),
             ("C_full", "raw_DDA"), ("JPEG_only", "A_sx"),
             ("both_deltas", "JPEG_only"), ("C_full", "JPEG_only"))
    deltas = {f"{new}-minus-{old}": {key: [] for key in keys} for new, old in pairs}
    for _ in range(n):
        ids = rng.integers(0, len(blocks), size=len(blocks))
        ix = np.concatenate([blocks[i] for i in ids])
        current = {}
        for name, (score, pred) in models.items():
            yy, ss, pp = y[ix], score[ix], pred[ix]
            real, fake = yy == 0, yy == 1
            sensitivity = np.mean(pp[fake] == 1)
            specificity = np.mean(pp[real] == 0)
            current[name] = {
                "roc_auc": roc_auc_score(yy, ss),
                "accuracy": np.mean(pp == yy),
                "balanced_accuracy": (sensitivity + specificity) / 2,
                "real_fpr": 1 - specificity,
            }
            for key in keys:
                samples[name][key].append(current[name][key])
        for new, old in pairs:
            comparison = f"{new}-minus-{old}"
            for key in keys:
                deltas[comparison][key].append(current[new][key] - current[old][key])
    rows = []
    for name, by_metric in samples.items():
        for key, values in by_metric.items():
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            rows.append({"comparison": name, "metric": key, "ci_low": lo, "ci_high": hi})
    for comparison, by_metric in deltas.items():
        for key, values in by_metric.items():
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            rows.append({"comparison": comparison, "metric": key,
                         "ci_low": lo, "ci_high": hi})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("results/dda_vote_20261010/source"))
    parser.add_argument("--output", type=Path, default=Path("results/dda_vote_20261010"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    source, output = args.source, args.output
    output.mkdir(parents=True, exist_ok=True)
    all_metrics, all_intervals, individual_metrics, rules_by_checkpoint = [], [], [], {}
    provenance = {}
    for checkpoint in CHECKPOINTS:
        paths = {
            "pilot": source / "features" / f"pilot_{checkpoint}_group_clean.csv",
            "confirm": source / "features" / f"confirm_{checkpoint}_group_clean.csv",
            "locked": source / "features" / f"locked_{checkpoint}.csv",
        }
        for split in SPLITS:
            paths[f"predictions_{split}"] = source / "features" / (
                f"predictions_{'confirm_group_clean' if split == 'confirm' else 'locked'}_{checkpoint}.csv"
            )
        provenance[checkpoint] = {name: file_hash(path) for name, path in paths.items()}
        frames = {split: pd.read_csv(path) for split, path in paths.items()}
        for split in ("pilot", *SPLITS):
            validate_features(frames[split], f"{checkpoint}/{split}")
        bases = {split: set(frames[split].base_image_id) for split in ("pilot", *SPLITS)}
        if any(bases[a] & bases[b] for a, b in (("pilot", "confirm"), ("pilot", "locked"), ("confirm", "locked"))):
            raise ValueError(f"{checkpoint}: base-image leakage between splits")
        pilot = frames["pilot"]
        rules = {name: fit_one_rule(pilot[name], pilot.label, name) for name in FEATURES}
        rules_by_checkpoint[checkpoint] = rules
        for split in SPLITS:
            df = frames[split]
            old = frames[f"predictions_{split}"]
            if set(df.id) != set(old.id):
                raise ValueError(f"{checkpoint}/{split}: old predictions have different IDs")
            old = old.set_index("id").loc[df.id]
            if not np.array_equal(df.label.to_numpy(int), old.label.to_numpy(int)):
                raise ValueError(f"{checkpoint}/{split}: label mismatch")
            output_rows = df[["id", "base_image_id", "group", "label"]].copy()
            vote_columns = []
            for name in FEATURES:
                column = f"vote_fake_{name}"
                output_rows[column] = cast_vote(df[name], rules[name])
                vote_columns.append(column)
            output_rows["fake_votes"] = output_rows[vote_columns].sum(axis=1)
            output_rows["pred_five_vote"] = (output_rows.fake_votes >= 3).astype(int)
            output_rows["score_raw_DDA"] = df.s_x.to_numpy(float)
            output_rows["pred_raw_DDA"] = (df.s_x.to_numpy(float) >= 0.5).astype(int)
            previous_models = {
                "A_sx": "A_sx", "B_response": "B_response",
                "JPEG_only": "abl_sx_djpeg",
                "VAE_only": "abl_sx_dvae", "both_deltas": "abl_sx_djpeg_dvae",
                "C_full": "C_full",
            }
            for name, previous in previous_models.items():
                output_rows[f"score_{name}"] = old[f"score_{previous}"].to_numpy(float)
                output_rows[f"pred_{name}"] = old[f"pred_{previous}"].to_numpy(int)
            output_rows.to_csv(output / f"predictions_{split}_{checkpoint}.csv", index=False)
            for feature, column in zip(FEATURES, vote_columns):
                vote = output_rows[column].to_numpy(int)
                individual_metrics.append({"checkpoint": checkpoint, "split": split,
                                           "feature": feature,
                                           "vote_fake_rate_real": float(vote[df.label.to_numpy(int) == 0].mean()),
                                           "vote_fake_rate_fake": float(vote[df.label.to_numpy(int) == 1].mean()),
                                           "balanced_accuracy": balanced_accuracy_score(df.label, vote)})
            models = {
                "five_vote": (output_rows.fake_votes.to_numpy(float), output_rows.pred_five_vote.to_numpy(int)),
                "raw_DDA": (output_rows.score_raw_DDA.to_numpy(float), output_rows.pred_raw_DDA.to_numpy(int)),
                "A_sx": (output_rows.score_A_sx.to_numpy(float), output_rows.pred_A_sx.to_numpy(int)),
                "B_response": (output_rows.score_B_response.to_numpy(float), output_rows.pred_B_response.to_numpy(int)),
                "JPEG_only": (output_rows.score_JPEG_only.to_numpy(float), output_rows.pred_JPEG_only.to_numpy(int)),
                "VAE_only": (output_rows.score_VAE_only.to_numpy(float), output_rows.pred_VAE_only.to_numpy(int)),
                "both_deltas": (output_rows.score_both_deltas.to_numpy(float), output_rows.pred_both_deltas.to_numpy(int)),
                "C_full": (output_rows.score_C_full.to_numpy(float), output_rows.pred_C_full.to_numpy(int)),
            }
            for scope in ("overall", "SD2.1", "SD3.5", "FLUX.1"):
                mask = np.ones(len(df), bool) if scope == "overall" else df.group.isin(("Real", scope)).to_numpy()
                for name, (score, prediction) in models.items():
                    all_metrics.append({"checkpoint": checkpoint, "split": split, "scope": scope,
                                        "model": name, "n": int(mask.sum()),
                                        **metrics(df.label.to_numpy(int)[mask], score[mask], prediction[mask])})
            if split == "locked" and args.bootstrap:
                for row in grouped_bootstrap(df, models, args.bootstrap):
                    all_intervals.append({"checkpoint": checkpoint, "split": split, **row})
    metrics_frame = pd.DataFrame(all_metrics)
    metrics_frame.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(individual_metrics).to_csv(output / "individual_votes.csv", index=False)
    if all_intervals:
        intervals_frame = pd.DataFrame(all_intervals)
        intervals_frame.to_csv(output / "bootstrap_ci.csv", index=False)
    (output / "rules.json").write_text(json.dumps({
        "method": "five independent pilot-fitted one-feature rules; equal votes; >=3 fake votes means fake",
        "positive_label": "fake=1", "fitting_metric": "pilot balanced accuracy",
        "split_policy": "fit pilot only; apply unchanged to confirm and locked",
        "note": "retrospective reuse of a previously evaluated locked split; not a fresh confirmatory test",
        "features": FEATURES, "rules": rules_by_checkpoint, "source_sha256": provenance,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# DDA 双参考与五票鉴伪实验", "",
        "使用相同的 DDA 三个分数：原图 `s(x)`、JPEG `s(J(x))`、VAE 重建后 JPEG `s(J(R(x)))`。",
        "Real=0，生成图=1。五个特征各从 pilot 学习一条方向和阈值规则；严格顺序特征学习成立时的投票方向。至少 3 票判假。",
        "两个 DDA checkpoint 分别拟合；confirm 和 locked 不参与规则选择。", "",
        "## Locked 总体结果", "",
        "| 权重 | 方法 | ROC-AUC | PR-AUC | ACC | bACC | 精确率 | 召回率 | 特异度 | F1 | 真图误报率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for checkpoint in CHECKPOINTS:
        rows = metrics_frame[(metrics_frame.checkpoint == checkpoint) &
                             (metrics_frame.split == "locked") &
                             (metrics_frame.scope == "overall")].set_index("model")
        for model in ("raw_DDA", "A_sx", "JPEG_only", "VAE_only", "both_deltas", "B_response", "C_full", "five_vote"):
            row = rows.loc[model]
            lines.append("| " + checkpoint + " | " + model + " | " + " | ".join(
                f"{row[key]:.4f}" for key in ("roc_auc", "pr_auc", "accuracy",
                "balanced_accuracy", "precision", "recall", "specificity", "f1", "real_fpr")
            ) + " |")
    lines += ["", "ACC、精确率和 F1 受此数据集 1:3 的真假比例影响；bACC 和真图误报率单独报告。", ""]
    if all_intervals:
        lines += ["## Locked 成对差值与 95% 分组 bootstrap 区间", "",
                  "按 COCO base image ID 抽样，每个基础图像的 Real、SD2.1、SD3.5、FLUX.1 一起保留。", "",
                  "| 权重 | 比较 | ΔACC | 95% CI | ΔbACC | 95% CI | ΔAUC | 95% CI |",
                  "|---|---|---:|---|---:|---|---:|---|"]
        for checkpoint in CHECKPOINTS:
            rows = metrics_frame[(metrics_frame.checkpoint == checkpoint) &
                                 (metrics_frame.split == "locked") &
                                 (metrics_frame.scope == "overall")].set_index("model")
            for new, old in (("JPEG_only", "A_sx"), ("both_deltas", "JPEG_only"),
                             ("C_full", "A_sx"), ("C_full", "JPEG_only"),
                             ("five_vote", "B_response"), ("five_vote", "C_full")):
                parts = []
                for key in ("accuracy", "balanced_accuracy", "roc_auc"):
                    point = rows.loc[new, key] - rows.loc[old, key]
                    ci = intervals_frame[(intervals_frame.checkpoint == checkpoint) &
                                         (intervals_frame.comparison == f"{new}-minus-{old}") &
                                         (intervals_frame.metric == key)].iloc[0]
                    parts += [f"{point:+.4f}", f"[{ci.ci_low:+.4f}, {ci.ci_high:+.4f}]"]
                lines.append(f"| {checkpoint} | {new} − {old} | " + " | ".join(parts) + " |")
        lines.append("")
    lines += ["## 各生成器与 Real 配对", "",
              "| 权重 | 生成器 | 方法 | bACC | 假图召回率 | 真图特异度 |",
              "|---|---|---|---:|---:|---:|"]
    for checkpoint in CHECKPOINTS:
        for group in ("SD2.1", "SD3.5", "FLUX.1"):
            for model in ("C_full", "five_vote"):
                row = metrics_frame[(metrics_frame.checkpoint == checkpoint) &
                                    (metrics_frame.split == "locked") &
                                    (metrics_frame.scope == group) &
                                    (metrics_frame.model == model)].iloc[0]
                lines.append(f"| {checkpoint} | {group} | {model} | {row.balanced_accuracy:.4f} | {row.recall:.4f} | {row.specificity:.4f} |")
    lines += ["", "## 五条 pilot 规则", ""]
    for checkpoint in CHECKPOINTS:
        lines.append(f"**{checkpoint}**")
        lines.append("")
        for name in FEATURES:
            rule = rules_by_checkpoint[checkpoint][name]
            expression = (f"{name} == {rule['fake_when']}" if rule["kind"] == "boolean"
                          else f"{name} {'≥' if rule['direction'] == 'ge' else '<'} {rule['threshold']:.6g}")
            lines.append(f"- {expression} 投假；pilot bACC {rule['pilot_balanced_accuracy']:.4f}")
        lines.append("")
    lines += ["## 解释边界", "",
              "- 五票共享三个基础分数，票之间相关，不能理解为五份独立证据。",
              "- 相对位置沿用原实验 `1e-8` 分母保护；严格顺序用 `s(J(x)) < s(x) < s(J(R(x)))`。",
              "- locked 集曾用于旧模型的研究结论；本次是回顾性新分析，不能称为全新的盲测确认。",
              "- `metrics.csv` 含 confirm 与 locked、总体与逐生成器结果；`individual_votes.csv` 含每一票的真假投票率；逐图投票见 `predictions_*.csv`。", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(metrics_frame.query("split == 'locked' and scope == 'overall'")[
        ["checkpoint", "model", "roc_auc", "accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "mcc", "real_fpr"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
