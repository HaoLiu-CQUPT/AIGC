#!/usr/bin/env python3
"""Render the fixed AIGCDetectBenchmark pilot results as a concise report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GROUPS = (
    "progan", "biggan", "ADM", "Glide", "Midjourney",
    "stable_diffusion_v_1_4", "sd_xl", "wukong",
)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def delta(value: float) -> str:
    return f"{value * 100:+.2f} pp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    fetch = json.loads((root / "fetch_summary.json").read_text(encoding="utf-8"))
    audit = json.loads((root / "remote_source_audit.json").read_text(encoding="utf-8"))
    dda = json.loads((root / "dda_pilot_evaluation.json").read_text(encoding="utf-8"))
    cross = json.loads((root / "pilot_evaluation.json").read_text(encoding="utf-8"))
    vote = json.loads((root / "five_vote_pilot_evaluation.json").read_text(encoding="utf-8"))
    lines = [
        "# AIGCDetectBenchmark 外部 pilot 测试",
        "",
        "日期：2026-10-10。此报告只评估原先冻结的方法在另一套经典 AIGC 检测测试集上的迁移。",
        "",
        "## 样本与方法",
        "",
        "- 数据：[AIGCDetectBenchmark 官方测试集](https://github.com/Ekko-zn/AIGCDetectBenchmark) 的 `test_set.zip`；只从 test 划分抽取。8 个生成器各 100 Real + 100 Fake，共 1600 张。ProGAN 是部分非 DDA 基线的已见训练家族对照，以下七组等权宏平均不含 ProGAN。",
        "- 路径由固定 SHA-256 排序与种子 `20261010` 决定；下载阶段损坏/递补 0。所有图像解码、大小、文件 SHA-256 与分支哈希已核对；本次 1600 个哈希互异，与四份既有开发/测试清单完全哈希重叠为 0。",
        "- 对每张图固定构造原图、JPEG q=80、SD2.1 VAE 重建后 JPEG q=80。DDA 作者及复现权重分别比较冻结的 `A_sx` 与 `C_full`，并把此前冻结的五票规则与原始 DDA 0.5 阈值比较；NPR、UnivFD、RINE-4class 比较冻结的 `A0_original` 与 `A3_full`。没有使用本基准重训、调阈值或选择模型。",
        "- AUC 和平衡准确率按每个生成器自己的 100 Real + 100 Fake 计算，再对七组等权平均。下表误报率也是各组等权平均；bootstrap 区间见逐组表及 JSON。",
        "",
        "## 七组外部类别等权平均",
        "",
        "| 检测器 / 权重 | 原图 AUC | 融合 AUC | ΔAUC | 原图 bAcc | 融合 bAcc | ΔbAcc | Real FPR 原图→融合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    entries = []
    for checkpoint, obj in dda["checkpoints"].items():
        groups = [obj["groups"][g] for g in GROUPS if g != "progan"]
        a = {metric: float(np.mean([item["A_sx"][metric] for item in groups]))
             for metric in ("auc", "balanced_accuracy", "real_fpr")}
        c = {metric: float(np.mean([item["C_full"][metric] for item in groups]))
             for metric in ("auc", "balanced_accuracy", "real_fpr")}
        entries.append((f"DDA {checkpoint}", a, c))
    for baseline, obj in cross["baselines"].items():
        groups = [obj["groups"][g] for g in GROUPS if g != "progan"]
        a = {metric: float(np.mean([item["A0"][metric] for item in groups]))
             for metric in ("auc", "balanced_accuracy", "real_fpr")}
        c = {metric: float(np.mean([item["A3"][metric] for item in groups]))
             for metric in ("auc", "balanced_accuracy", "real_fpr")}
        entries.append((baseline, a, c))
    for name, a, c in entries:
        lines.append(
            f"| {name} | {a['auc']:.4f} | {c['auc']:.4f} | {c['auc']-a['auc']:+.4f} | "
            f"{pct(a['balanced_accuracy'])} | {pct(c['balanced_accuracy'])} | "
            f"{delta(c['balanced_accuracy']-a['balanced_accuracy'])} | "
            f"{pct(a['real_fpr'])}→{pct(c['real_fpr'])} |"
        )
    lines += [
        "",
        "## 已冻结五票规则（七组等权平均）",
        "",
        "| DDA 权重 | 原图 AUC | 五票 AUC | ΔAUC | 原图 bAcc | 五票 bAcc | Real FPR 原图→五票 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for checkpoint, obj in vote["checkpoints"].items():
        m = obj["non_progan_equal_group_macro"]
        lines.append(
            f"| {checkpoint} | {m['raw_auc']:.4f} | {m['vote_auc']:.4f} | "
            f"{m['vote_minus_raw_auc']:+.4f} | {pct(m['raw_balanced_accuracy'])} | "
            f"{pct(m['vote_balanced_accuracy'])} | {pct(m['raw_real_fpr'])}→{pct(m['vote_real_fpr'])} |"
        )
    lines += [
        "",
        "## 逐生成器 ΔAUC（融合 − 原图，95% 成对分层 bootstrap 区间）",
        "",
        "| 生成器 | DDA author | DDA reproduced | NPR | UnivFD | RINE-4class |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        cells = []
        for checkpoint in ("author", "reproduced"):
            item = dda["checkpoints"][checkpoint]["groups"][group]
            low, high = item["auc_delta_95ci"]
            cells.append(f"{item['C_minus_A_auc']:+.3f} [{low:+.3f}, {high:+.3f}]")
        for baseline in ("npr", "univfd", "rine4"):
            item = cross["baselines"][baseline]["groups"][group]
            low, high = item["auc_delta_95ci"]
            cells.append(f"{item['auc_delta']:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "ProGAN 是部分非 DDA 基线的已见训练家族对照，不进入七组宏平均。区间仅用于这个固定 pilot 样本，不替代完整测试集评估。",
        "",
        "## 判读",
        "",
        "- DDA 两个权重的 C_full 在七个外部类别上的 AUC 点估计均低于原图 A_sx；作者权重宏平均 −0.0396，复现权重 −0.0168。原始 DDA 已有很高 AUC，固定响应融合在这套样本上没有提供泛化增益。",
        "- 最近提出的五票规则迁移更差：作者权重 AUC 0.7342、复现权重 0.7463，Real FPR 分别从原始 DDA 的 2.71% 和 6.43% 升到 29.14% 和 30.14%。五票共享三个分数，不能视作五条独立证据。",
        "- NPR 的 A3 在七组 AUC 均下降；UnivFD 的宏平均 AUC +0.0173，但冻结阈值下 Real FPR 从 37.14% 升至 56.29%；RINE 的宏平均 AUC −0.0032，bAcc 升高且 FPR 下降。响应信息能影响不同检测器，但方向与部署指标不稳定。",
        "- 这些结果与既有 EvalGEN 结果共同说明：当前固定融合器不能被概括为在经典 AIGC 基准上普遍有效。下一轮若要修改融合器或阈值，应先固定独立开发集，再以未参与此轮查看的完整测试样本作确认。",
        "",
        "## 文件与限制",
        "",
        f"- 抽样清单 SHA-256：`{fetch['selection_sha256']}`；远端审计确认 `{audit['rows']}` 张原图。逐图原始分数、逐组指标、bootstrap 区间分别见 `scores/`、`dda_pilot_evaluation.json`、`five_vote_pilot_evaluation.json`、`pilot_evaluation.json`。",
        "- 本次只抽每类 100 张，是外部 pilot。DDA 与跨架构模型的冻结阈值来自 COCO 开发数据，跨数据集 bAcc/FPR 受校准漂移影响；AUC 更适合判断排序迁移。",
        "- ProGAN 可能出现在部分检测器的训练语料；SD1.4/SDXL 与已用 SD 家族也有关联。此处“外部”指独立基准图像，不能把所有七组称为严格未见生成器。不同基准论文的公开准确率因训练与抽样不同，不能直接与本表数值相减。",
        "- 只审计了文件 SHA-256，尚未对全部图像做感知重复检索；原始基准的尺寸、JPEG 质量与生成器来源可能相关，响应差异不能直接解释为生成机制因果证据。",
        "",
    ]
    path = root / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
