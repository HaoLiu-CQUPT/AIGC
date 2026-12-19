#!/usr/bin/env python3
"""Build response tables, preregistered statistics, and required visualizations."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score


SOURCES = ["Real", "SD2.1", "SD3.5", "FLUX.1"]
REFERENCES = ["SD2.1", "SD3.5", "FLUX.1"]


def bootstrap_mean_ci(values, seed=20260923, repeats=10000):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for start in range(0, repeats, 1000):
        count = min(1000, repeats - start)
        means[start:start + count] = rng.choice(x, size=(count, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_effect(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x != 0)]
    return np.nan if not len(x) else float((np.sum(x > 0) - np.sum(x < 0)) / len(x))


def add_test(rows, family, checkpoint, source, contrast, values, alternative="greater", metric="delta_logit_matched"):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) and np.any(x != 0):
        result = wilcoxon(x, alternative=alternative, zero_method="wilcox")
        statistic, p = float(result.statistic), float(result.pvalue)
    else:
        statistic, p = np.nan, 1.0
    estimate, low, high = bootstrap_mean_ci(x)
    rows.append({
        "family": family, "checkpoint": checkpoint, "source_group": source, "contrast": contrast,
        "metric": metric, "n": len(x), "estimate_mean_paired_difference": estimate,
        "bootstrap_95ci_low": low, "bootstrap_95ci_high": high, "test": "paired Wilcoxon signed-rank",
        "alternative": alternative, "statistic": statistic, "p_raw": p, "paired_rank_biserial": paired_effect(x),
    })


def holm(values):
    p = np.asarray(values, dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.where(np.isfinite(p))[0]
    order = valid[np.argsort(p[valid])]
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, p[index] * (m - rank)))
        result[index] = running
    return result


def load_quality(experiment, split):
    frames, repeats, failures = [], [], []
    for reference in REFERENCES:
        root = experiment / split / "reconstructions" / reference
        path = root / "reconstruction_metrics.csv"
        if path.exists():
            d = pd.read_csv(path)
            frames.append(d)
        path = root / "repeat_reconstruction_metrics.csv"
        if path.exists():
            d = pd.read_csv(path)
            repeats.append(d)
        path = root / "failed_samples.csv"
        if path.exists() and path.stat().st_size:
            try:
                failures.append(pd.read_csv(path))
            except pd.errors.EmptyDataError:
                pass
    return (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(),
        pd.concat(repeats, ignore_index=True) if repeats else pd.DataFrame(),
        pd.concat(failures, ignore_index=True) if failures else pd.DataFrame(),
    )


def build_responses(scores, quality, repeats):
    keys = ["sample_id", "base_id", "source_group", "reference_vae", "checkpoint"]
    pivot_logit = scores.pivot_table(index=keys, columns="variant", values="logit", aggfunc="first")
    pivot_score = scores.pivot_table(index=keys, columns="variant", values="fake_score", aggfunc="first")
    rows = pivot_logit.reset_index()[keys].copy()
    for variant in pivot_logit.columns:
        rows[f"{variant}_logit"] = pivot_logit[variant].values
    for variant in pivot_score.columns:
        rows[f"{variant}_score"] = pivot_score[variant].values
    required = ["original", "identity_png", "jpeg_original_444", "reconstructed", "jpeg_reconstructed_444"]
    for name in required:
        for suffix in ("logit", "score"):
            column = f"{name}_{suffix}"
            if column not in rows:
                rows[column] = np.nan
    rows["original_logit"] = rows["original_logit"]
    rows["original_score"] = rows["original_score"]
    rows["jpeg_original_logit"] = rows["jpeg_original_444_logit"]
    rows["jpeg_original_score"] = rows["jpeg_original_444_score"]
    rows["reconstructed_logit"] = rows["reconstructed_logit"]
    rows["reconstructed_score"] = rows["reconstructed_score"]
    rows["jpeg_reconstructed_logit"] = rows["jpeg_reconstructed_444_logit"]
    rows["jpeg_reconstructed_score"] = rows["jpeg_reconstructed_444_score"]
    rows["delta_logit_raw"] = rows["reconstructed_logit"] - rows["original_logit"]
    rows["delta_score_raw"] = rows["reconstructed_score"] - rows["original_score"]
    rows["delta_logit_matched"] = rows["jpeg_reconstructed_logit"] - rows["jpeg_original_logit"]
    rows["delta_score_matched"] = rows["jpeg_reconstructed_score"] - rows["jpeg_original_score"]
    rows["abs_delta_logit_matched"] = rows["delta_logit_matched"].abs()
    rows["identity_delta_logit"] = rows["identity_png_logit"] - rows["original_logit"]
    rows["identity_delta_score"] = rows["identity_png_score"] - rows["original_score"]
    qcols = ["sample_id", "base_id", "source_group", "reference_vae", "PSNR", "SSIM", "LPIPS", "pixel_L1", "pixel_L2",
             "high_frequency_energy_delta", "jpeg_quality", "input_width", "input_height", "reconstruction_width", "reconstruction_height", "error"]
    qcols = [c for c in qcols if c in quality]
    rows = rows.merge(quality[qcols], on=["sample_id", "base_id", "source_group", "reference_vae"], how="left")
    rows["subsampling"] = 0
    rows["error"] = rows.get("error", "").fillna("")
    if not repeats.empty:
        rkeys = ["sample_id", "base_id", "source_group", "reference_vae"]
        keep = rkeys + [c for c in repeats if c.startswith("first_") or c.startswith("second_")]
        rows = rows.merge(repeats[keep], on=rkeys, how="left")
        if "repeat_reconstructed_logit" in rows and "reconstructed_logit" in rows:
            rows["repeat_delta_logit_raw"] = rows["repeat_reconstructed_logit"] - rows["reconstructed_logit"]
        if "jpeg_repeat_reconstructed_444_logit" in rows and "jpeg_reconstructed_444_logit" in rows:
            rows["repeat_delta_logit_matched"] = rows["jpeg_repeat_reconstructed_444_logit"] - rows["jpeg_reconstructed_444_logit"]
    return rows


def statistics(responses):
    tests = []
    for checkpoint in sorted(responses.checkpoint.unique()):
        data = responses[responses.checkpoint == checkpoint]
        for source in ["SD2.1", "SD3.5", "FLUX.1"]:
            block = data[data.source_group == source]
            pivot = block.pivot(index="sample_id", columns="reference_vae", values="abs_delta_logit_matched")
            if set(REFERENCES).issubset(pivot.columns):
                cross = pivot[[r for r in REFERENCES if r != source]].mean(axis=1)
                add_test(tests, "H1_DDA", checkpoint, source, "cross_abs_minus_diagonal_abs", cross - pivot[source])
            for metric, direction in (("LPIPS", 1), ("PSNR", -1), ("SSIM", -1)):
                if metric not in block:
                    continue
                p = block.pivot(index="sample_id", columns="reference_vae", values=metric)
                if set(REFERENCES).issubset(p.columns):
                    cross = p[[r for r in REFERENCES if r != source]].mean(axis=1)
                    values = direction * (cross - p[source])
                    contrast = f"{'cross_minus_diagonal' if direction == 1 else 'diagonal_minus_cross'}_{metric}"
                    add_test(tests, "H1_image", checkpoint, source, contrast, values, metric=metric)
        for source in ["SD3.5", "FLUX.1"]:
            pivot = data[data.source_group == source].pivot(index="sample_id", columns="reference_vae", values="delta_logit_matched")
            if set(REFERENCES).issubset(pivot.columns):
                for other in [r for r in REFERENCES if r != "SD2.1"]:
                    add_test(tests, "H2_SD21_specific", checkpoint, source, f"SD2.1_minus_{other}", pivot["SD2.1"] - pivot[other])
        for reference in REFERENCES:
            block = data[data.reference_vae == reference]
            real = block[block.source_group == "Real"]
            for fake in ["SD2.1", "SD3.5", "FLUX.1"]:
                other = block[block.source_group == fake]
                x, y = real.delta_logit_matched.dropna(), other.delta_logit_matched.dropna()
                if len(x) and len(y):
                    u = mannwhitneyu(x, y, alternative="two-sided")
                    labels = np.r_[np.zeros(len(x)), np.ones(len(y))]
                    feature = np.r_[x, y]
                    auc = roc_auc_score(labels, feature)
                    auc = max(auc, 1 - auc)
                    tests.append({"family": "Real_vs_Fake", "checkpoint": checkpoint, "source_group": fake,
                                  "contrast": f"Real_vs_{fake}@{reference}", "metric": "delta_logit_matched", "n": len(x) + len(y),
                                  "estimate_mean_paired_difference": float(y.mean() - x.mean()), "bootstrap_95ci_low": np.nan,
                                  "bootstrap_95ci_high": np.nan, "test": "Mann-Whitney U", "alternative": "two-sided",
                                  "statistic": float(u.statistic), "p_raw": float(u.pvalue), "paired_rank_biserial": np.nan,
                                  "diagnostic_AUROC_direction_free": float(auc)})
        for (source, reference), block in data.groupby(["source_group", "reference_vae"]):
            clean = block[["delta_logit_matched", "LPIPS", "PSNR"]].dropna()
            if len(clean) >= 3:
                for metric in ("LPIPS", "PSNR"):
                    rho, p = spearmanr(clean.delta_logit_matched, clean[metric])
                    tests.append({"family": "correlation", "checkpoint": checkpoint, "source_group": source,
                                  "contrast": f"delta_vs_{metric}@{reference}", "metric": metric, "n": len(clean),
                                  "estimate_mean_paired_difference": rho, "bootstrap_95ci_low": np.nan, "bootstrap_95ci_high": np.nan,
                                  "test": "Spearman", "alternative": "two-sided", "statistic": rho, "p_raw": p,
                                  "paired_rank_biserial": np.nan})
        try:
            import statsmodels.formula.api as smf
            for source in SOURCES:
                block = data[data.source_group == source].dropna(subset=["delta_logit_matched", "LPIPS"])
                if len(block) >= 12 and block.reference_vae.nunique() == 3:
                    fit = smf.ols("delta_logit_matched ~ LPIPS + C(reference_vae)", data=block).fit(cov_type="HC3")
                    for term in [t for t in fit.params.index if t.startswith("C(reference_vae)")]:
                        tests.append({"family": "LPIPS_adjusted", "checkpoint": checkpoint, "source_group": source,
                                      "contrast": term, "metric": "delta_logit_matched", "n": len(block),
                                      "estimate_mean_paired_difference": float(fit.params[term]), "bootstrap_95ci_low": float(fit.conf_int().loc[term, 0]),
                                      "bootstrap_95ci_high": float(fit.conf_int().loc[term, 1]), "test": "OLS HC3 controlling LPIPS",
                                      "alternative": "two-sided", "statistic": float(fit.tvalues[term]), "p_raw": float(fit.pvalues[term]),
                                      "paired_rank_biserial": np.nan})
        except ImportError:
            pass
    result = pd.DataFrame(tests)
    if not result.empty:
        result["p_holm"] = holm(result.p_raw)
    return result


def aggregates(responses):
    def summary(group):
        d = group.delta_logit_matched
        a = group.abs_delta_logit_matched
        return pd.Series({
            "n": len(group), "delta_logit_median": d.median(), "delta_logit_mean": d.mean(),
            "delta_logit_q25": d.quantile(.25), "delta_logit_q75": d.quantile(.75),
            "positive_fraction": (d > 0).mean(), "negative_fraction": (d < 0).mean(),
            "abs_delta_logit_median": a.median(), "delta_score_median": group.delta_score_matched.median(),
            "LPIPS_median": group.LPIPS.median(), "PSNR_median": group.PSNR.median(), "SSIM_median": group.SSIM.median(),
            "identity_abs_delta_logit_median": group.identity_delta_logit.abs().median(),
        })
    return responses.groupby(["checkpoint", "source_group", "reference_vae"], observed=True).apply(summary).reset_index()


def plot_heatmaps(aggregate, figures, split):
    metrics = [("delta_logit_median", "Median Δlogit (matched)", "coolwarm"),
               ("abs_delta_logit_median", "Median |Δlogit| (matched)", "magma"),
               ("LPIPS_median", "Median LPIPS", "viridis"), ("PSNR_median", "Median PSNR ↑", "viridis")]
    for checkpoint in aggregate.checkpoint.unique():
        block = aggregate[aggregate.checkpoint == checkpoint]
        for metric, label, cmap in metrics:
            table = block.pivot(index="source_group", columns="reference_vae", values=metric).reindex(index=SOURCES, columns=REFERENCES)
            plt.figure(figsize=(6.6, 5.2))
            sns.heatmap(table, annot=True, fmt=".3g", cmap=cmap, center=0 if metric == "delta_logit_median" else None)
            plt.title(f"{label}\n{checkpoint}; {split}; JPEG q80 4:4:4")
            plt.xlabel("Test-time reference VAE"); plt.ylabel("Input source")
            plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_{metric}_heatmap.png", dpi=180); plt.close()


def plots(responses, repeats, aggregate, figures, split):
    figures.mkdir(parents=True, exist_ok=True)
    plot_heatmaps(aggregate, figures, split)
    for checkpoint in responses.checkpoint.unique():
        data = responses[responses.checkpoint == checkpoint]
        plt.figure(figsize=(12, 6)); sns.violinplot(data=data, x="source_group", y="delta_logit_matched", hue="reference_vae", cut=0)
        plt.axhline(0, color="black", lw=.8); plt.title(f"Matched logit response by source/reference\n{checkpoint}; q80 4:4:4; n={len(data)}")
        plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_response_violin.png", dpi=180); plt.close()

        fake = data[data.source_group != "Real"]
        diag = fake[fake.source_group == fake.reference_vae][["sample_id", "source_group", "abs_delta_logit_matched"]].rename(columns={"abs_delta_logit_matched": "diagonal"})
        cross = fake[fake.source_group != fake.reference_vae].groupby(["sample_id", "source_group"]).abs_delta_logit_matched.mean().rename("cross").reset_index()
        paired = diag.merge(cross)
        if len(paired):
            plt.figure(figsize=(6, 6)); sns.scatterplot(data=paired, x="diagonal", y="cross", hue="source_group", alpha=.65)
            lim = np.nanmax(paired[["diagonal", "cross"]].values); plt.plot([0, lim], [0, lim], "k--")
            plt.title(f"Diagonal vs cross |Δlogit|\n{checkpoint}; n={len(paired)}; above line supports H1")
            plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_diagonal_cross_scatter.png", dpi=180); plt.close()

        pivot = data[data.source_group.isin(["SD3.5", "FLUX.1"])].pivot_table(index=["sample_id", "source_group"], columns="reference_vae", values="delta_logit_matched")
        if set(REFERENCES).issubset(pivot.columns):
            diffs = pivot.reset_index()
            diffs["SD21_minus_own"] = diffs["SD2.1"] - diffs.apply(lambda r: r[r["source_group"]], axis=1)
            plt.figure(figsize=(7, 5)); sns.stripplot(data=diffs, x="source_group", y="SD21_minus_own", alpha=.5, jitter=.25)
            plt.axhline(0, color="black", lw=.8); plt.title(f"SD2.1-reference minus own-reference Δlogit\n{checkpoint}; positive supports H2")
            plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_sd21_paired_difference.png", dpi=180); plt.close()

        plt.figure(figsize=(8, 6)); sns.scatterplot(data=data, x="LPIPS", y="delta_logit_matched", hue="reference_vae", style="source_group", alpha=.55)
        plt.title(f"DDA logit response vs LPIPS\n{checkpoint}; n={len(data)}")
        plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_response_vs_lpips.png", dpi=180); plt.close()

        plt.figure(figsize=(8, 6)); sns.scatterplot(data=data, x="original_logit", y="original_score", hue="source_group", alpha=.55)
        plt.title(f"Sigmoid saturation: fake score vs logit\n{checkpoint}; n={len(data)}")
        plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_score_vs_logit.png", dpi=180); plt.close()

        plt.figure(figsize=(10, 5)); sns.boxplot(data=data, x="source_group", y="delta_logit_matched", hue="reference_vae", showfliers=False)
        plt.axhline(0, color="black", lw=.8); plt.title(f"Real control and fake-source response distributions\n{checkpoint}; q80 4:4:4")
        plt.tight_layout(); plt.savefig(figures / f"{checkpoint}_real_fake_distributions.png", dpi=180); plt.close()

    if not repeats.empty:
        long = repeats.melt(id_vars=["source_group", "reference_vae"], value_vars=["first_LPIPS", "second_LPIPS"], var_name="pass", value_name="LPIPS")
        plt.figure(figsize=(11, 5)); sns.boxplot(data=long, x="source_group", y="LPIPS", hue="pass", showfliers=False)
        plt.title(f"First vs second reconstruction LPIPS\n{split}; lower second pass supports approximate fixed point")
        plt.tight_layout(); plt.savefig(figures / "repeat_first_second_lpips.png", dpi=180); plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--split", choices=("smoke", "main"), required=True)
    args = parser.parse_args()
    root = args.experiment / args.split
    scores = pd.read_csv(root / "per_image_scores.csv")
    quality, repeats, failures = load_quality(args.experiment, args.split)
    quality.to_csv(root / "per_image_quality_metrics.csv", index=False)
    responses = build_responses(scores, quality, repeats)
    responses.to_csv(root / "per_image_responses.csv", index=False)
    aggregate = aggregates(responses)
    aggregate.to_csv(root / "aggregate_matrix.csv", index=False)
    tests = statistics(responses)
    tests.to_csv(root / "statistical_tests.csv", index=False)
    if failures.empty:
        failures = pd.DataFrame(columns=["stage", "sample_id", "base_id", "source_group", "reference_vae", "error", "traceback"])
    failures.to_csv(root / "failed_samples.csv", index=False)
    plots(responses, repeats, aggregate, root / "figures", args.split)
    summary = {"split": args.split, "response_rows": len(responses), "quality_rows": len(quality), "failed_rows": len(failures), "test_rows": len(tests)}
    (root / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
