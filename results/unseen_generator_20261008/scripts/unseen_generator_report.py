#!/usr/bin/env python3
"""Generate Chinese full and plain-language reports from frozen result tables."""
import argparse
import json
from pathlib import Path

import pandas as pd

STRICT = ["GoT", "Infinity", "NOVA", "OmniGen"]
ALL_GENERATORS = STRICT + ["Flux"]
NEAR = ["Flux"]
BASELINES = ["npr", "univfd", "rine4"]
MODELS = ["A0_original", "A1_jpeg", "A2_vae", "A3_full", "B_response"]
BASELINE_LABELS = {"npr": "NPR", "univfd": "UnivFD", "rine4": "RINE-4class"}


def f(value, digits=4):
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def pct(value):
    return "—" if pd.isna(value) else f"{100 * float(value):.2f}%"


def generate(root):
    tables = root / "tables"
    audit_path = root / "inputs/test/source_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    duplicates = pd.read_csv(root / "inputs/test/duplicate_file_hashes.csv")
    provenance = json.loads((root / "baseline_provenance.json").read_text(encoding="utf-8"))
    lines = [
        "# 未见生成器泛化实验最终报告", "",
        "日期：2026-10-08  ",
        "主问题：融合器仅在 SD2.1、SD3.5、FLUX.1 开发后，是否能迁移到此前没用于本方法开发/选择的生成器家族？", "",
        "## 结论摘要", "",
        "本报告的 strict-unseen 范围仅指融合方法的训练、调参、阈值与版本选择均未使用 GoT、Infinity、NOVA、OmniGen。项目以前做过 DDA 原 detector 在 EvalGEN 上的评测并看过结果；这次没有用那些结果挑双参考特征或模型，历史暴露在此披露。NPR、UnivFD、RINE-4class 固定 checkpoint 的训练语料也无法逐一追溯到所有生成器，故不宣称这些 detector 本体从未见过它们。", "",
        "主方法 A3_full 为 `[z_x, delta_jpeg, delta_vae]`，对照 A0_original 为 `[z_x]`。下表为四个 strict-unseen 家族等权平均的 AUC；区间来自按类别分层的成对分组 bootstrap。", "",
        "| Detector | A0 宏平均 AUC | A3 宏平均 AUC | A3−A0（95% CI） | Real FPR：A0→A3 | FPR 变化 95% CI | 判读 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    overall = {}
    for baseline in BASELINES:
        m = pd.read_csv(tables / f"{baseline}_metrics.csv")
        c = pd.read_csv(tables / f"{baseline}_comparisons.csv")
        ci = pd.read_csv(tables / f"{baseline}_bootstrap_ci.csv")
        a0 = m[(m.generator == "STRICT_MACRO") & (m.model == "A0_original")].iloc[0]
        a3 = m[(m.generator == "STRICT_MACRO") & (m.model == "A3_full")].iloc[0]
        d = c[c.generator == "STRICT_MACRO"].iloc[0]
        auc_ci = ci[ci.generator == "STRICT_MACRO"].iloc[0]
        real = c[c.generator == STRICT[0]].iloc[0]
        if auc_ci.ci_low > 0:
            verdict = "四家族宏平均显著为正"
        elif d.auc_delta > 0:
            verdict = "点估计为正，区间跨 0"
        else:
            verdict = "宏平均未提升"
        fpr_verdict = "；Real FPR 显著升高" if real.real_fpr_delta_ci_low > 0 and real.real_fpr_exact_mcnemar_p < .05 else (
            "；Real FPR 点估计升高" if real.real_fpr_delta_A3_minus_A0 > 0 else "；Real FPR 未升高"
        )
        verdict += fpr_verdict
        overall[baseline] = {"auc_delta": float(d.auc_delta), "auc_ci": [float(auc_ci.ci_low), float(auc_ci.ci_high)],
                             "fpr_delta": float(real.real_fpr_delta_A3_minus_A0),
                             "fpr_ci": [float(real.real_fpr_delta_ci_low), float(real.real_fpr_delta_ci_high)],
                             "verdict": verdict}
        lines.append(
            f"| {BASELINE_LABELS[baseline]} | {f(a0.roc_auc)} | {f(a3.roc_auc)} | {f(d.auc_delta,4)} [{f(auc_ci.ci_low)}, {f(auc_ci.ci_high)}] | {pct(real.A0_real_fpr)}→{pct(real.A3_real_fpr)} | [{pct(real.real_fpr_delta_ci_low)}, {pct(real.real_fpr_delta_ci_high)}] | {verdict} |"
        )

    lines += ["", "## 定义与数据", "",
              "- **未见生成器**：不是只换图片，而是生成器家族不在融合器开发/选择用过的 SD2.1、SD3.5、FLUX.1 中，也没有用这些 EvalGEN 家族选特征、超参数、阈值或模型版本。严格主测试为 GoT、Infinity、NOVA、OmniGen。Flux 与 FLUX.1 可能同族，只作 near-seen 单列。",
              "- 数据目录、README、逐图路径/标签/内容 ID/分辨率/模式及 SHA-256 在 `inputs/test/data_manifest.csv`；每张图及两条衍生分支的 SHA-256 在 `inputs/test/branch_manifest.csv`。损坏项/重复项和缺失项分别见 `exclusions.csv`、`duplicate_file_hashes.csv`、`availability_exclusions.csv`。",
              f"- EvalGEN README 给出 553 个 GenEval prompt。实际可用图数：GoT 11,060；Infinity 11,060；NOVA 11,059；OmniGen 11,059；near-seen Flux 11,060。NOVA 缺 `a_photo_of_a_green_couch_12.jpg`，OmniGen 缺 `a_photo_of_a_handbag_and_a_refrigerator_17.jpg`；未按结果删生成器或样本。",
              f"- Real 来源是 MSCOCO-val2017。总计 5,000 张；从 pilot、完整 confirm 与既有 locked manifest 的 3,010 个已用 base ID 中排除后，测试 Real pool 冻结为 {audit['group_counts'].get('Real',0):,} 张。按 ID 与开发/locked 内容隔离；没有声称它们与 GenEval prompts 一一配对。",
              "- EvalGEN 假图同一 prompt 下的 20 个采样及跨生成器同 prompt 内容相关；bootstrap 按 prompt ID 成组重采样。Real 按 COCO image ID 成组重采样；每次分别对真/假类别抽样，并在四个 strict 家族间共享抽取的 prompt/Real 样本，以保持成对比较和类别结构。",
              (f"- 文件 hash 审计发现 {int(duplicates['count'].sum() - len(duplicates))} 个额外的完全重复样本，位于同一 prompt 内容组（详见 `duplicate_file_hashes.csv`）；按预注册分组保留于同一 bootstrap cluster。" if len(duplicates) else "- 文件 hash 审计未发现测试图像之间的完全重复文件。"),
              "- DDA 融合开发集使用 pilot + confirm；confirm 中与 pilot 重叠的 126 个 base ID 整组删除。每个 detector 的 development 是 2,257 张图、2,010 个唯一 base ID。cross-baseline locked 数据从未用于本轮拟合、阈值或版本选择。", "",
              "## 每张图的变换与分数", "",
              "对同一来源图像 `x` 统一生成：原图 `x`、JPEG q=80 4:2:0 的 `J80(x)`、固定 SD2.1 VAE 后再 JPEG 的 `J80(R21(x))`。VAE 输入作中心裁切到 8 的倍数、RGB、归一化到 [-1,1]、采样后验再解码；每个 image ID 的随机种子固定为 SHA-256 前 8 位。所有类别和 detector 共用这组变换。",
              "Detector raw logits 为 `z_x`、`z_J`、`z_VJ`；响应 `delta_jpeg=z_J-z_x`、`delta_vae=z_VJ-z_J`。原始 sigmoid 分数只作附加存档，不用于构造响应。A0 只用原图 logit；A3 同时使用原图 logit 与两个响应。A1/A2/B 是协议固定的消融。融合器为 `StandardScaler + class-balanced L2 LogisticRegression(C=1,max_iter=2000)`；阈值只按开发集 bAcc 选择，因此它不是“零训练”方法。", "",
              "## 逐生成器结果", ""]
    for baseline in BASELINES:
        m = pd.read_csv(tables / f"{baseline}_metrics.csv")
        c = pd.read_csv(tables / f"{baseline}_comparisons.csv")
        ci = pd.read_csv(tables / f"{baseline}_bootstrap_ci.csv")
        lines += [f"### {BASELINE_LABELS[baseline]}", "",
                  "| Generator | Scope | A0 AUC | A1 AUC | A2 AUC | A3 AUC | B AUC | A3−A0 AUC（95% CI） | bAcc A0→A3 | TPR A0→A3 | Real FPR A0→A3 | 修正/新增错误 | McNemar p | TPR@FPR 1% / 5% / 10%（A3） |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for gen in ALL_GENERATORS:
            part = m[m.generator == gen].set_index("model")
            comp = c[c.generator == gen].iloc[0]
            interval = ci[ci.generator == gen].iloc[0]
            a0, a3 = part.loc["A0_original"], part.loc["A3_full"]
            lines.append(
                f"| {gen} | {'strict-unseen' if gen in STRICT else 'near-seen'} | {f(part.loc['A0_original','roc_auc'])} | {f(part.loc['A1_jpeg','roc_auc'])} | {f(part.loc['A2_vae','roc_auc'])} | {f(part.loc['A3_full','roc_auc'])} | {f(part.loc['B_response','roc_auc'])} | {f(comp.auc_delta)} [{f(interval.ci_low)}, {f(interval.ci_high)}] | {pct(a0.balanced_accuracy)}→{pct(a3.balanced_accuracy)} | {pct(a0.tpr)}→{pct(a3.tpr)} | {pct(a0.real_fpr)}→{pct(a3.real_fpr)} | {comp.A0_wrong_A3_correct}/{comp.A0_correct_A3_wrong} | {f(comp.exact_mcnemar_p,5)} | {pct(a3.tpr_at_fpr_1pct)} / {pct(a3.tpr_at_fpr_5pct)} / {pct(a3.tpr_at_fpr_10pct)} |"
            )
        lines.append("")
        lines += ["A3−A0 Real FPR 配对变化（按 held-out COCO image ID bootstrap；exact McNemar）：", "",
                  "| Generator comparator | A0 Real FPR | A3 Real FPR | ΔFPR（95% CI） | 新增 Real FP / 修正 Real FP | exact p |",
                  "|---|---:|---:|---:|---:|---:|"]
        for gen in STRICT + NEAR:
            comp = c[c.generator == gen].iloc[0]
            lines.append(f"| {gen} | {pct(comp.A0_real_fpr)} | {pct(comp.A3_real_fpr)} | {pct(comp.real_fpr_delta_A3_minus_A0)} [{pct(comp.real_fpr_delta_ci_low)}, {pct(comp.real_fpr_delta_ci_high)}] | {int(comp.A0_real_TN_to_A3_FP)} / {int(comp.A0_real_FP_to_A3_TN)} | {f(comp.real_fpr_exact_mcnemar_p,5)} |")
        lines.append("")

    lines += ["## Detector、VAE 与运行审计", "",
              "| Baseline | Official commit | Frozen checkpoint | SHA-256 | Official transform |",
              "|---|---|---|---|---|"]
    p = provenance["official_repositories"]
    prep = provenance["preprocessing"]
    for key, label in [("NPR", "NPR"), ("UnivFD", "UnivFD"), ("RINE-4class", "RINE-4class")]:
        entry = p[key]
        transform = prep["NPR"] if key == "NPR" else prep["UnivFD"] if key == "UnivFD" else prep["RINE-4class"]
        lines.append(f"| {label} | `{entry['commit']}` | `{Path(entry['checkpoint']).name}` | `{entry['checkpoint_sha256']}` | {transform} |")
    lines += ["", f"共享 OpenAI CLIP ViT-L/14 文件 SHA-256：`{provenance['shared_backbone']['sha256']}`；这三种 detector 未使用 DINOv2。固定 VAE 文件 SHA-256：`{provenance['fixed_reference_vae']['weights_sha256']}`。其来源记录为 `sd2-community/stable-diffusion-2-1/vae`，但精确上游 revision 未记录，本次固定使用已 hash 的现有本地文件并披露该限制。", "",
              "GPU 正式运行前按协议查询八张 RTX 4090；本轮只使用当时空闲的 GPU 0–4。smoke 对六张图的原图/JPEG/VAE-JPEG 三分支完成路径、hash、可读性、RGB 与有限 logit 检查；smoke 未参与拟合。", "",
              "## 结果图与可复现文件", "",
              "- `figures/*_roc_a0_vs_a3.png`：各 detector、逐家族 A0/A3 ROC。",
              "- `figures/*_auc_delta_by_generator.png`：生成器逐项 AUC 增量与分组 bootstrap CI。",
              "- `figures/*_real_fpr_tpr.png`：开发阈值下 Real FPR 与 fake TPR。",
              "- `figures/*_strict_vs_near_seen.png`：strict-unseen 宏平均与 Flux near-seen 分开展示。",
              "- `scores/development/`、`scores/test/`：三分支 raw logits 与 fake score；`models/`：模型文件、scaler 参数、系数、截距、阈值与 hash。",
              "- `tables/*_metrics.csv`：五模型逐生成器指标和 strict 宏平均；`*_comparisons.csv`：A3−A0、错误转移、McNemar 与 Real FPR；`*_bootstrap_ci.csv`：逐生成器和 strict 宏平均置信区间。",
              "- `inputs/test/`：来源 manifest、两条派生分支 manifest、文件 hash、缺失/排除与重复审计。",
              "- `RUN_UNSEEN_GENERATOR_COMMANDS.md` 和 `unseen_generator_*.py`：完整命令与脚本。", "",
              "## 限制与解释", "",
              "AUC 变好不保证实际部署更安全；必须同时看固定开发阈值的 Real FPR 及其配对变化。测试 ROC 的 TPR@固定 FPR 是测试曲线上的诊断点，不是部署阈值。宏平均按四个生成器等权计算，不把四个家族和重复 Real 对照拼成一个假装独立的总体。near-seen Flux 完全不进入 strict 宏平均。VAE 精确上游 revision 未保存；固定文件 hash 保证本次可复核，但不能追溯到作者逐字节构造版本。", "",
              "### 不超过 10 行的白话结论", ""]
    for baseline in BASELINES:
        v = overall[baseline]
        lines.append(f"- {BASELINE_LABELS[baseline]}：strict-unseen 宏平均 ΔAUC {v['auc_delta']:+.4f}（95% CI {v['auc_ci'][0]:+.4f} 至 {v['auc_ci'][1]:+.4f}）；Real FPR 变化 {v['fpr_delta']:+.2%}。")
    lines += ["- 这支持的是 EvalGEN 上这四个固定未见家族的迁移证据，不代表对所有未来生成器都泛化。",
              "- Flux 与 FLUX.1 近邻，单独报告，不拿它支撑 strict-unseen 结论。",
              "- Real FPR 的升降见上表；不能只凭 AUC 上升称部署更安全。",
              "- 下一步优先在第二个独立数据源复验，并确保真实图来源及模型训练集可追溯。"]
    patch = json.loads((root / "evaluation_patch_log.json").read_text(encoding="utf-8"))
    lines += ["", "## 统计实现修复记录", "",
              f"- 评估器在首次正式运行后修复了结果字典初始化和按标签分别索引 bootstrap 权重的实现错误；失败尝试没有写出指标，模型、阈值与 raw scores 均未改变。详见 `evaluation_patch_log.json`；最终评估脚本 SHA-256：`{patch['final_evaluation_script_sha256']}`。"]
    plot_patch = json.loads((root / "presentation_patch_log.json").read_text(encoding="utf-8"))
    lines += ["", "## 绘图实现修复", "", f"- ROC 绘图曾把五种模型堆叠标签用于单模型曲线；已改为标签与分数按同一模型筛选。该绘图错误未影响指标表。详见 `presentation_patch_log.json`；绘图脚本 SHA-256：`{plot_patch['final_plot_script_sha256']}`。"]
    report_patch = json.loads((root / "report_patch_log.json").read_text(encoding="utf-8"))
    lines += ["", "## 报告脚本修复", "", f"- 修正未定义的 near-seen 家族列表别名，仅恢复最终报告生成；不涉及指标、图或分数。详见 `report_patch_log.json`；报告脚本 SHA-256：`{report_patch['final_report_script_sha256']}`。"]
    report = "\n".join(lines) + "\n"
    (root / "FINAL_UNSEEN_GENERATOR_REPORT.md").write_text(report, encoding="utf-8")

    plain = [
        "# 组会白话说明：未见生成器泛化实验", "",
        "这次把融合器只用 SD2.1、SD3.5、FLUX.1 的开发数据拟合，最终拿 EvalGEN 中四个不同家族 GoT、Infinity、NOVA、OmniGen 检验。Flux 和 FLUX.1 可能近亲，所以 Flux 只作 near-seen 对照。",
        "测试用 1,990 张没有进入开发或旧 locked 测试的 COCO-val 真图；四个严格未见家族的图片分别与同一批真图做比较。EvalGEN 文件名提供共享 prompt ID，统计按 prompt 和真实图片 ID 分组，避免把同一内容采样误当成完全独立。",
        "每张图都走原图、JPEG q80 4:2:0、固定 SD2.1 VAE 重建后再 JPEG 三条分支。detector 输出 raw logit，再算 JPEG 和 VAE 的相邻变化。A0 只用原图分数，A3 用原图分数和两个变化量。",
        "各 detector 结果如下：", "",
        "| Detector | strict-unseen ΔAUC（95% CI） | Real FPR 变化 | 结果判读 |",
        "|---|---:|---:|---|",
    ]
    for baseline in BASELINES:
        v = overall[baseline]
        plain.append(f"| {BASELINE_LABELS[baseline]} | {v['auc_delta']:+.4f} [{v['auc_ci'][0]:+.4f}, {v['auc_ci'][1]:+.4f}] | {v['fpr_delta']:+.2%} [{v['fpr_ci'][0]:+.2%}, {v['fpr_ci'][1]:+.2%}] | {v['verdict']} |")
    plain += ["", "这是对四个 EvalGEN 家族的证据，不等于保证未来所有生成器都有效。项目之前见过 DDA detector 在 EvalGEN 上的成绩，但本轮双参考特征和融合器只在已见的三个 SD/Flux 家族上开发。VAE 文件 revision 记录不全；权重 hash 已固定。真实图误报代价要和 AUC 一起读。"]
    plain.append("评估代码修复记录见 `evaluation_patch_log.json`；修复只涉及实现错误，没有更改模型、阈值或测试分数。")
    (root / "GROUP_MEETING_UNSEEN_GENERATOR_PLAIN_LANGUAGE.md").write_text("\n".join(plain) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(root / "FINAL_UNSEEN_GENERATOR_REPORT.md"), "strict_macro": overall}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    generate(args.root)


if __name__ == "__main__":
    main()
