#!/usr/bin/env python3
"""Audit the original five-response-feature fusion on the benchmark pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score


FEATURES = [
    "s_x", "delta_jpeg", "delta_vae_matched", "relative_position",
    "dual_order", "min_margin",
]
GROUPS = [
    "progan", "biggan", "ADM", "Glide", "Midjourney",
    "stable_diffusion_v_1_4", "sd_xl", "wukong",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(y: np.ndarray, score: np.ndarray, prediction: np.ndarray) -> dict:
    real = y == 0
    fake = y == 1
    fpr = float(prediction[real].mean())
    tpr = float(prediction[fake].mean())
    return {
        "auc": float(roc_auc_score(y, score)),
        "balanced_accuracy": (1.0 - fpr + tpr) / 2.0,
        "real_fpr": fpr,
        "fake_tpr": tpr,
    }


def apply_model(frame: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    columns = spec["features"]
    x = frame[columns].to_numpy(float)
    mean = np.asarray(spec["scaler_mean"], dtype=float)
    scale = np.asarray(spec["scaler_scale"], dtype=float)
    coefficient = np.asarray(spec["coefficients_standardized"], dtype=float)
    if not (x.shape[1] == len(mean) == len(scale) == len(coefficient)):
        raise ValueError("Model dimension mismatch")
    score = expit(((x - mean) / scale) @ coefficient + float(spec["intercept"]))
    return score, score >= float(spec["threshold"])


def build_features(selection: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    if scores.duplicated(["id", "variant"]).any():
        raise ValueError("Duplicate branch score")
    if set(scores.variant) != {"original", "jpeg", "vae_jpeg"}:
        raise ValueError("Incorrect branch names")
    if len(scores) != 3 * len(selection):
        raise ValueError("Incomplete branch scores")
    observed = scores.groupby("id").agg(
        group=("group", "first"), label=("label", "first"),
        branches=("variant", "nunique"), groups=("group", "nunique"),
        labels=("label", "nunique"),
    ).reset_index()
    if (observed.branches.ne(3) | observed.groups.ne(1) | observed.labels.ne(1)).any():
        raise ValueError("Branch IDs or labels inconsistent")
    expected = selection[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
    actual = observed[["id", "group", "label"]].sort_values("id").reset_index(drop=True)
    if not expected.equals(actual):
        raise ValueError("Score rows do not match frozen selection")
    wide = scores.pivot(index="id", columns="variant", values="fake_score").reset_index()
    frame = selection[["id", "group", "label"]].merge(wide, on="id", validate="one_to_one")
    frame["s_x"] = frame.original.astype(float)
    frame["s_jx"] = frame.jpeg.astype(float)
    frame["s_jrx"] = frame.vae_jpeg.astype(float)
    frame["delta_jpeg"] = frame.s_jx - frame.s_x
    frame["delta_vae_matched"] = frame.s_jrx - frame.s_jx
    frame["relative_position"] = (frame.s_x - frame.s_jx) / (frame.s_jrx - frame.s_jx + 1e-8)
    frame["dual_order"] = ((frame.s_jx < frame.s_x) & (frame.s_x < frame.s_jrx)).astype(int)
    frame["min_margin"] = np.minimum(frame.s_x - frame.s_jx, frame.s_jrx - frame.s_x)
    if not np.isfinite(frame[FEATURES].to_numpy(float)).all():
        raise ValueError("Nonfinite feature")
    return frame


def fmt_metrics(stats: dict) -> str:
    return f"{stats['auc']:.4f} | {stats['balanced_accuracy']:.2%} | {stats['real_fpr']:.2%}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    selection_path = root / "selection.csv"
    selection = pd.read_csv(selection_path, dtype={"id": str})
    if len(selection) != 1600 or selection.duplicated("id").any():
        raise ValueError("Unexpected frozen sample")
    if list(selection.groupby(["group", "label"]).size().unique()) != [100]:
        raise ValueError("Unexpected group or class size")
    previous = json.loads((root / "dda_pilot_evaluation.json").read_text(encoding="utf-8"))
    if digest(selection_path) != previous["selection_sha256"]:
        raise ValueError("Selection has changed")

    result = {"selection_sha256": digest(selection_path), "features": FEATURES, "checkpoints": {}}
    lines = [
        "# AIGCDetectBenchmark：原始五特征加权融合法复核",
        "",
        "测试范围：官方 `test_set.zip` 的固定抽样，每个生成器 100 真图 + 100 生成图，八组共 1600 张。",
        "这是官方测试集的**抽样测试**，不是完整测试集成绩；本轮没有重训或重调阈值。",
        "",
        "## 正确流程",
        "",
        "![包含五个响应特征的 DDA C_full 框架图](../../output/test_time_response_framework.png)",
        "",
        "两次图像变换产生三个分数；从三个分数计算**五个响应特征**。`C_full` 同时使用原图分数，",
        "因此模型有六个输入系数。特征为 `delta_jpeg`、`delta_vae_matched`、`relative_position`、",
        "`dual_order`、`min_margin`。输入是 DDA 的 sigmoid 假图分数，沿用原实验冻结的",
        "标准化器、逻辑回归系数和判别阈值。作者与复现 DDA checkpoint 分别评估。",
        "",
        "| 五个响应特征 | 固定定义 |",
        "|---|---|",
        "| JPEG 分数变化 `delta_jpeg` | `s_jx − s_x` |",
        "| VAE 匹配响应 `delta_vae_matched` | `s_jrx − s_jx` |",
        "| 相对位置 `relative_position` | `(s_x − s_jx)/(s_jrx − s_jx + 1e-8)` |",
        "| 顺序成立 `dual_order` | `1[s_jx < s_x < s_jrx]` |",
        "| 最小间隔 `min_margin` | `min(s_x − s_jx, s_jrx − s_x)` |",
        "",
        "先前图片中的 `z_x`、`Δ_J`、`Δ_V` 是跨检测器的三输入 `A3_full` 示意，",
        "只列了两项变化量；它没有完整画出本次 DDA 主方法的五个响应特征。",
        "",
        "AUC 比较原图分数 `s_x` 与 `C_full`；`A_sx` 是只用 `s_x` 的学习型校准，",
        "其 AUC 与 `s_x` 相同。平衡准确率与真图误报率同时列出原图 0.5 阈值、",
        "`A_sx` 冻结阈值及 `C_full` 冻结阈值，以免阈值差异被误解为排序增益。",
        "",
        "## 七个非 ProGAN 组等权宏平均",
        "",
        "| DDA checkpoint | 方法 | AUC | 平衡准确率 | 真图误报率 |",
        "|---|---|---:|---:|---:|",
    ]
    detail = []
    for checkpoint in ("author", "reproduced"):
        score_path = root / "scores" / f"dda_{checkpoint}.csv"
        if digest(score_path) != previous["checkpoints"][checkpoint]["scores_sha256"]:
            raise ValueError(f"{checkpoint} score file has changed")
        frame = build_features(selection, pd.read_csv(score_path, dtype={"id": str}))
        predictions = {"raw_DDA_0p5": (frame.s_x.to_numpy(float), frame.s_x.to_numpy(float) >= .5)}
        model_hashes = {}
        for name, required in (("A_sx", ["s_x"]), ("C_full", FEATURES)):
            model_path = root / "dda_models" / f"{checkpoint}__main__{name}.json"
            if digest(model_path) != previous["checkpoints"][checkpoint]["model_json_sha256"][name]:
                raise ValueError(f"{name} model metadata has changed")
            spec = json.loads(model_path.read_text(encoding="utf-8"))
            if spec["features"] != required or spec["name"] != name or spec["checkpoint"] != checkpoint:
                raise ValueError(f"Incorrect frozen feature list for {checkpoint}/{name}")
            predictions[name] = apply_model(frame, spec)
            model_hashes[name] = digest(model_path)
        groups = {}
        for group in GROUPS:
            sub = frame.group == group
            y = frame.loc[sub, "label"].to_numpy(int)
            if len(y) != 200 or sum(y) != 100:
                raise ValueError(f"Unexpected class balance in {group}")
            groups[group] = {
                name: summary(y, score[sub.to_numpy()], pred[sub.to_numpy()])
                for name, (score, pred) in predictions.items()
            }
            for name in ("raw_DDA_0p5", "A_sx", "C_full"):
                old = previous["checkpoints"][checkpoint]["groups"][group][name]
                for metric in ("auc", "balanced_accuracy", "real_fpr", "fake_tpr"):
                    if abs(groups[group][name][metric] - old[metric]) > 1e-10:
                        raise ValueError(f"Audit mismatch: {checkpoint}/{group}/{name}/{metric}")
        macro = {}
        for name in ("raw_DDA_0p5", "A_sx", "C_full"):
            macro[name] = {
                metric: float(np.mean([groups[group][name][metric] for group in GROUPS if group != "progan"]))
                for metric in ("auc", "balanced_accuracy", "real_fpr", "fake_tpr")
            }
            lines.append(f"| {checkpoint} | {name} | {fmt_metrics(macro[name])} |")
        delta = macro["C_full"]["auc"] - macro["A_sx"]["auc"]
        lines.append(f"| {checkpoint} | C_full − 原图 ΔAUC | {delta:+.4f} | — | — |")
        result["checkpoints"][checkpoint] = {
            "score_sha256": digest(score_path), "model_json_sha256": model_hashes,
            "groups": groups, "non_progan_equal_group_macro": macro,
            "c_full_minus_original_auc": delta,
        }
        detail.append((checkpoint, groups))
    lines += [
        "",
        "## 逐生成器 AUC：原图 → 五特征融合",
        "",
        "| 生成器 | 作者 DDA | ΔAUC | 复现 DDA | ΔAUC |",
        "|---|---:|---:|---:|---:|",
    ]
    author = detail[0][1]
    reproduced = detail[1][1]
    for group in GROUPS:
        a = author[group]
        r = reproduced[group]
        ad = a["C_full"]["auc"] - a["A_sx"]["auc"]
        rd = r["C_full"]["auc"] - r["A_sx"]["auc"]
        lines.append(
            f"| {group} | {a['A_sx']['auc']:.4f} → {a['C_full']['auc']:.4f} | {ad:+.4f} "
            f"| {r['A_sx']['auc']:.4f} → {r['C_full']['auc']:.4f} | {rd:+.4f} |"
        )
    lines += [
        "",
        "结论：这次固定抽样中，原始五特征加权融合在七个非 ProGAN 组的 AUC",
        "对两个 DDA checkpoint 均没有提升。此处只检验先前冻结的融合器；",
        "已查看的样本不能作为后续重调权重后的新盲测。",
        "",
        "原始数据与逐组 bootstrap 区间见 `dda_pilot_evaluation.json`；",
        "此复核没有使用五票规则。",
        "",
    ]
    (root / "c_full_only_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "C_FULL_ONLY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({ck: rec["non_progan_equal_group_macro"] for ck, rec in result["checkpoints"].items()}, indent=2))


if __name__ == "__main__":
    main()
