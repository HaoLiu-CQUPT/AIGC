#!/usr/bin/env python3
"""Create preregistered summary plots from frozen unseen-generator outputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

STRICT = ["GoT", "Infinity", "NOVA", "OmniGen"]
GENERATORS = STRICT + ["Flux"]
COLORS = {"GoT": "#0072B2", "Infinity": "#D55E00", "NOVA": "#009E73", "OmniGen": "#CC79A7", "Flux": "#777777"}


def plot_baseline(root, baseline):
    tables = root / "tables"
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(tables / f"{baseline}_metrics.csv")
    comps = pd.read_csv(tables / f"{baseline}_comparisons.csv")
    ci = pd.read_csv(tables / f"{baseline}_bootstrap_ci.csv")
    preds = pd.read_csv(tables / f"{baseline}_predictions.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharex=True, sharey=True)
    for ax, gen in zip(axes, GENERATORS):
        part = preds[(preds.group.isin(["Real", gen]))]
        for model, style in [("A0_original", "-"), ("A3_full", "--")]:
            model_part = part[part.model == model]
            y = model_part.label.to_numpy(int)
            score = model_part.score.to_numpy(float)
            fpr, tpr, _ = roc_curve(y, score)
            auc = roc_auc_score(y, score)
            ax.plot(fpr, tpr, linestyle=style, color=COLORS[gen], label=f"{gen} {model} AUC={auc:.3f}")
        ax.plot([0, 1], [0, 1], color="black", alpha=.3, linewidth=1)
        ax.set_title(f"{gen} ({'strict-unseen' if gen in STRICT else 'near-seen'})")
        ax.set_xlabel("False positive rate")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle(f"{baseline}: A0 vs A3 ROC; Flux is near-seen and excluded from strict macro")
    fig.tight_layout()
    fig.savefig(figures / f"{baseline}_roc_a0_vs_a3.png", dpi=180)
    plt.close(fig)

    comp = comps[comps.generator.isin(GENERATORS)].set_index("generator")
    cis = ci.set_index("generator")
    vals = [float(comp.loc[g, "auc_delta"]) for g in GENERATORS]
    lows = [float(cis.loc[g, "ci_low"]) for g in GENERATORS]
    highs = [float(cis.loc[g, "ci_high"]) for g in GENERATORS]
    x = np.arange(len(GENERATORS))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, gen in enumerate(GENERATORS):
        ax.errorbar(i, vals[i], yerr=[[vals[i] - lows[i]], [highs[i] - vals[i]]], fmt="o",
                    color=COLORS[gen], capsize=4, markersize=7)
    ax.axvline(3.5, color="black", linestyle=":", linewidth=1.5, label="Strict / near-seen boundary")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, GENERATORS)
    ax.set_ylabel("AUC(A3) − AUC(A0), 95% grouped bootstrap CI")
    ax.set_title(f"{baseline}: generator-wise AUC change")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / f"{baseline}_auc_delta_by_generator.png", dpi=180)
    plt.close(fig)

    metric_a = metrics[(metrics.model == "A0_original") & metrics.generator.isin(GENERATORS)].set_index("generator")
    metric_c = metrics[(metrics.model == "A3_full") & metrics.generator.isin(GENERATORS)].set_index("generator")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    width = .36
    for offset, (model, frame) in enumerate([("A0", metric_a), ("A3", metric_c)]):
        axes[0].bar(x + (offset - .5) * width, [frame.loc[g, "real_fpr"] for g in GENERATORS], width, label=model)
        axes[1].bar(x + (offset - .5) * width, [frame.loc[g, "tpr"] for g in GENERATORS], width, label=model)
    for ax, title, ylabel in [(axes[0], "Real false positive rate", "Real FPR at development threshold"),
                              (axes[1], "Fake true positive rate", "TPR at development threshold")]:
        ax.axvline(3.5, color="black", linestyle=":", linewidth=1.5)
        ax.set_xticks(x, GENERATORS)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.25)
        ax.legend()
    fig.suptitle(f"{baseline}: A0 vs A3 operating-point comparison; Flux is near-seen")
    fig.tight_layout()
    fig.savefig(figures / f"{baseline}_real_fpr_tpr.png", dpi=180)
    plt.close(fig)

    macro = ci.loc[ci.generator == "STRICT_MACRO"].iloc[0]
    flux = ci.loc[ci.generator == "Flux"].iloc[0]
    macro_comp = comps.loc[comps.generator == "STRICT_MACRO"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(float(macro_comp.auc_delta), 1,
                xerr=[[float(macro_comp.auc_delta) - float(macro.ci_low)], [float(macro.ci_high) - float(macro_comp.auc_delta)]],
                fmt="o", color="#0072B2", capsize=5, label="Strict-unseen macro (4 families)")
    flux_delta = float(comp.loc["Flux", "auc_delta"])
    ax.errorbar(flux_delta, 0,
                xerr=[[flux_delta - float(flux.ci_low)], [float(flux.ci_high) - flux_delta]],
                fmt="s", color="#777777", capsize=5, label="Flux near-seen (separate)")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks([0, 1], ["Near-seen", "Strict-unseen macro"])
    ax.set_xlabel("AUC(A3) − AUC(A0), 95% grouped bootstrap CI")
    ax.set_title(f"{baseline}: strict-unseen and near-seen are distinct")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(figures / f"{baseline}_strict_vs_near_seen.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--baselines", nargs="+", default=["npr", "univfd", "rine4"])
    args = p.parse_args()
    for baseline in args.baselines:
        plot_baseline(args.root, baseline)
        print("PLOTS_COMPLETE", baseline, flush=True)


if __name__ == "__main__":
    main()
