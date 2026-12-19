#!/usr/bin/env python3
"""Fit development-only fusion models and evaluate the frozen unseen-generator test."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = {
    "A0_original": ["z_x"],
    "A1_jpeg": ["z_x", "delta_jpeg"],
    "A2_vae": ["z_x", "delta_vae"],
    "A3_full": ["z_x", "delta_jpeg", "delta_vae"],
    "B_response": ["delta_jpeg", "delta_vae"],
}
STRICT = ["GoT", "Infinity", "NOVA", "OmniGen"]
NEAR = ["Flux"]
SEED = 20261008


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wide_scores(paths):
    data = pd.concat([pd.read_csv(p, dtype={"id": str, "base_image_id": str, "content_id": str}) for p in paths], ignore_index=True)
    if "content_id" not in data.columns:
        data["content_id"] = "COCO:" + data["base_image_id"].astype(str)
    keys = ["id", "base_image_id", "content_id", "group", "label", "split", "baseline"]
    wide = data.pivot(index=keys, columns="variant", values="logit").reset_index()
    needed = {"original", "jpeg", "vae_jpeg"}
    if not needed.issubset(wide.columns):
        raise ValueError(f"Missing branch logits: {sorted(needed - set(wide.columns))}")
    if wide.duplicated(["id", "split", "baseline"]).any():
        raise ValueError("Repeated image/baseline/split rows in branch logits")
    for c in ("original", "jpeg", "vae_jpeg"):
        wide[c] = pd.to_numeric(wide[c], errors="raise")
    wide["z_x"] = wide["original"]
    wide["delta_jpeg"] = wide["jpeg"] - wide["original"]
    wide["delta_vae"] = wide["vae_jpeg"] - wide["jpeg"]
    if not np.isfinite(wide[["z_x", "delta_jpeg", "delta_vae"]].to_numpy()).all():
        raise ValueError("Non-finite raw detector logits")
    wide["label"] = wide.label.astype(int)
    return wide


def best_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores)
    bacc = (tpr + 1 - fpr) / 2
    return float(thresholds[int(np.nanargmax(bacc))])


def fit(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    development = wide_scores([args.pilot, args.confirm])
    pilot = development[development.split == "pilot"]
    confirm = development[development.split == "confirm"]
    overlap = set(pilot.base_image_id.astype(str)) & set(confirm.base_image_id.astype(str))
    clean_confirm = confirm[~confirm.base_image_id.astype(str).isin(overlap)]
    development = pd.concat([pilot, clean_confirm], ignore_index=True)
    if development.label.nunique() != 2:
        raise ValueError("Development set lacks both classes")

    baseline = args.baseline
    baselines = [baseline] if baseline != "all" else ["npr", "univfd", "rine4"]
    provenance_path = args.out.parent / "baseline_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    checkpoint_keys = {"npr": "NPR", "univfd": "UnivFD", "rine4": "RINE-4class"}
    checkpoint_meta = provenance.get("official_repositories", {})
    code_hashes = {
        "fit_and_evaluation_script_sha256": sha256(Path(__file__)),
        "score_script_sha256": sha256(args.out.parent / "unseen_generator_score.py")
        if (args.out.parent / "unseen_generator_score.py").exists() else "",
        "baseline_score_logic_sha256": sha256(args.out.parent / "cross_baseline_score.py")
        if (args.out.parent / "cross_baseline_score.py").exists() else "",
    }
    results = []
    for base in baselines:
        frame = development[development.baseline == base].copy()
        y = frame.label.to_numpy(int)
        model_map, threshold_map, model_meta = {}, {}, {}
        for name, columns in FEATURES.items():
            estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=2000,
                    random_state=SEED,
                ),
            )
            estimator.fit(frame[columns].to_numpy(float), y)
            pred_score = estimator.predict_proba(frame[columns].to_numpy(float))[:, 1]
            threshold = best_threshold(y, pred_score)
            scaler = estimator.named_steps["standardscaler"]
            logistic = estimator.named_steps["logisticregression"]
            model_map[name] = estimator
            threshold_map[name] = threshold
            model_meta[name] = {
                "features": columns,
                "standard_scaler_mean": scaler.mean_.tolist(),
                "standard_scaler_variance": scaler.var_.tolist(),
                "standard_scaler_scale": scaler.scale_.tolist(),
                "coefficient": logistic.coef_.reshape(-1).tolist(),
                "intercept": float(logistic.intercept_[0]),
                "threshold": threshold,
                "development_n": len(frame),
                "development_unique_base_ids": int(frame.base_image_id.nunique()),
                "development_class_counts": {str(k): int(v) for k, v in frame.label.value_counts().items()},
                "resubstitution_auc_diagnostic_only": float(roc_auc_score(y, pred_score)),
            }
        model_path = out / f"{base}_frozen.joblib"
        joblib.dump({"baseline": base, "models": model_map, "thresholds": threshold_map, "features": FEATURES}, model_path)
        input_hashes = {str(p): sha256(p) for p in (args.pilot, args.confirm)}
        meta = {
            "baseline": base, "protocol_seed": SEED,
            "training_split": "pilot + confirm with all overlapping base_image_id records removed from confirm",
            "pilot_rows": int(len(pilot[pilot.baseline == base])),
            "confirm_rows": int(len(confirm[confirm.baseline == base])),
            "overlapping_base_ids_removed": len(overlap),
            "development_rows": len(frame),
            "development_unique_base_ids": int(frame.base_image_id.nunique()),
            "estimator": "StandardScaler + class-balanced L2 LogisticRegression(C=1,max_iter=2000)",
            "random_state": SEED, "threshold_rule": "maximum development balanced accuracy on fitted development scores",
            "models": model_meta, "model_file": str(model_path),
            "model_file_sha256": sha256(model_path), "development_score_sha256": input_hashes,
            "scripts_sha256": code_hashes,
            "detector_checkpoint": checkpoint_meta.get(checkpoint_keys[base], {}).get("checkpoint", ""),
            "detector_checkpoint_sha256": checkpoint_meta.get(checkpoint_keys[base], {}).get("checkpoint_sha256", ""),
            "clip_backbone_sha256": provenance.get("shared_backbone", {}).get("sha256", ""),
            "strict_unseen_test_seen": False,
        }
        meta_path = out / f"{base}_frozen.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(meta)
        print("FROZEN", base, meta["model_file_sha256"], flush=True)

    audit = {
        "pilot_base_ids": int(pilot.base_image_id.nunique()),
        "confirm_base_ids": int(confirm.base_image_id.nunique()),
        "pilot_confirm_overlap_base_ids": len(overlap),
        "clean_development_base_ids": int(development.base_image_id.nunique()),
        "locked_test_scores_read": False,
        "baselines": results,
    }
    (out / "development_freeze_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


def auc_from_order(order, starts, y, weights):
    sorted_weights = weights[order]
    sorted_labels = y[order]
    neg = np.add.reduceat(sorted_weights * (sorted_labels == 0), starts)
    pos = np.add.reduceat(sorted_weights * (sorted_labels == 1), starts)
    below = np.cumsum(neg) - neg
    denom = pos.sum() * neg.sum()
    if denom <= 0:
        return np.nan
    return float(np.sum(pos * (below + 0.5 * neg)) / denom)


def order_info(y, scores):
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    return order, starts


def grouped_bootstrap(frame, score_a, score_b, repeats=10000, seed=SEED):
    """Paired stratified cluster bootstrap: real IDs and shared GenEval prompt IDs."""
    rng = np.random.default_rng(seed)
    reals = frame[frame.label == 0].copy().reset_index(drop=True)
    generators = [g for g in STRICT + NEAR if (frame.group == g).any()]
    real_groups = sorted(reals.base_image_id.astype(str).unique())
    real_lookup = {g: i for i, g in enumerate(real_groups)}
    real_row_groups = np.array([real_lookup[x] for x in reals.base_image_id.astype(str)])
    prompt_ids = sorted(set(frame.loc[frame.label == 1, "content_id"].astype(str)))
    prompt_lookup = {g: i for i, g in enumerate(prompt_ids)}
    values = {g: np.empty(repeats) for g in generators}
    macro = np.empty(repeats)
    prep = {}
    for gen in generators:
        fake = frame[frame.group == gen].copy().reset_index(drop=True)
        sub = pd.concat([reals, fake], ignore_index=True)
        y = sub.label.to_numpy(int)
        row_group = np.empty(len(sub), dtype=int)
        row_group[:len(reals)] = real_row_groups
        row_group[len(reals):] = [prompt_lookup[x] for x in fake.content_id.astype(str)]
        prep[gen] = {
            "y": y,
            "real_group_rows": len(reals),
            "row_group": row_group,
            "scores_a": np.r_[score_a[frame.label.to_numpy() == 0], score_a[frame.group.to_numpy() == gen]],
            "scores_b": np.r_[score_b[frame.label.to_numpy() == 0], score_b[frame.group.to_numpy() == gen]],
        }
        prep[gen]["order_a"], prep[gen]["starts_a"] = order_info(y, prep[gen]["scores_a"])
        prep[gen]["order_b"], prep[gen]["starts_b"] = order_info(y, prep[gen]["scores_b"])
    for b in range(repeats):
        rdraw = rng.integers(0, len(real_groups), len(real_groups))
        pdraw = rng.integers(0, len(prompt_ids), len(prompt_ids))
        rw = np.bincount(rdraw, minlength=len(real_groups))
        pw = np.bincount(pdraw, minlength=len(prompt_ids))
        deltas = []
        for gen in generators:
            q = prep[gen]
            real_mask = q["y"] == 0
            weights = np.empty(len(q["y"]), dtype=float)
            weights[real_mask] = rw[q["row_group"][real_mask]]
            weights[~real_mask] = pw[q["row_group"][~real_mask]]
            auc_a = auc_from_order(q["order_a"], q["starts_a"], q["y"], weights)
            auc_b = auc_from_order(q["order_b"], q["starts_b"], q["y"], weights)
            values[gen][b] = auc_b - auc_a
            if gen in STRICT:
                deltas.append(values[gen][b])
        if deltas:
            macro[b] = float(np.mean(deltas))
    result = {g: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for g, v in values.items()}
    result["STRICT_MACRO"] = [float(np.quantile(macro, .025)), float(np.quantile(macro, .975))]
    return result


def score_metrics(y, probability, prediction):
    cm = confusion_matrix(y, prediction, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y, probability)
    at_fpr = {f"tpr_at_fpr_{int(level * 100)}pct": float(np.interp(level, fpr, tpr)) for level in (.01, .05, .10)}
    real_n = int((y == 0).sum())
    fake_n = int((y == 1).sum())
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return {
        "n": len(y), "n_real": real_n, "n_fake": fake_n,
        "roc_auc": float(roc_auc_score(y, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "tpr": tp / fake_n if fake_n else np.nan,
        "real_fpr": fp / real_n if real_n else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        **at_fpr,
    }


def evaluate(args):
    data = wide_scores([args.scores])
    data = data[data.baseline == args.baseline].copy().reset_index(drop=True)
    freeze_path = args.models / f"{args.baseline}_frozen.joblib"
    meta_path = args.models / f"{args.baseline}_frozen.json"
    frozen = joblib.load(freeze_path)
    frozen_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if frozen["baseline"] != args.baseline or frozen_meta["strict_unseen_test_seen"]:
        raise ValueError("Frozen model baseline mismatch or invalid freeze state")
    if sha256(freeze_path) != frozen_meta["model_file_sha256"]:
        raise ValueError("Frozen model hash changed after development freeze")

    rows, pred_rows = [], []
    metric_cache = {name: {} for name in FEATURES}
    all_probs, all_predictions = {}, {}
    for name, features in FEATURES.items():
        prob = frozen["models"][name].predict_proba(data[features].to_numpy(float))[:, 1]
        threshold = frozen["thresholds"][name]
        prediction = prob >= threshold
        all_probs[name], all_predictions[name] = prob, prediction
        pred_rows.append(pd.DataFrame({
            "id": data.id, "base_image_id": data.base_image_id, "content_id": data.content_id,
            "group": data.group, "label": data.label, "baseline": args.baseline,
            "model": name, "score": prob, "threshold": threshold,
            "prediction": prediction.astype(int),
        }))
        for gen in STRICT + NEAR:
            sub_idx = np.flatnonzero((data.group == "Real") | (data.group == gen))
            sub = data.iloc[sub_idx]
            y = sub.label.to_numpy(int)
            result = score_metrics(y, prob[sub_idx], prediction[sub_idx])
            metric_cache[name][gen] = result
            rows.append({
                "baseline": args.baseline, "generator": gen,
                "scope": "strict_unseen" if gen in STRICT else "near_seen",
                "model": name, "development_frozen_threshold": threshold,
                "threshold_scope": "development only",
                "test_roc_fpr_tpr_is_diagnostic_only": True,
                **result,
            })
        strict_macro = {
            metric: float(np.mean([metric_cache[name][gen][metric] for gen in STRICT]))
            for metric in ("roc_auc", "balanced_accuracy", "tpr", "real_fpr", "tpr_at_fpr_1pct", "tpr_at_fpr_5pct", "tpr_at_fpr_10pct")
        }
        rows.append({
            "baseline": args.baseline, "generator": "STRICT_MACRO",
            "scope": "strict_unseen_macro", "model": name,
            "development_frozen_threshold": frozen["thresholds"][name],
            "threshold_scope": "development only",
            "test_roc_fpr_tpr_is_diagnostic_only": True,
            "n": int(sum(metric_cache[name][g]["n"] for g in STRICT)),
            "n_real": int(metric_cache[name][STRICT[0]]["n_real"]),
            "n_fake": int(sum(metric_cache[name][g]["n_fake"] for g in STRICT)),
            **strict_macro,
            "macro_definition": "unweighted mean of four per-generator metrics; real observations repeated by generator",
        })

    y = data.label.to_numpy(int)
    paired_rows = []
    for gen in STRICT + NEAR:
        idx = np.flatnonzero((data.group == "Real") | (data.group == gen))
        sub_y = y[idx]
        a_score = all_probs["A0_original"][idx]
        b_score = all_probs["A3_full"][idx]
        a_pred = all_predictions["A0_original"][idx]
        b_pred = all_predictions["A3_full"][idx]
        a_correct, b_correct = a_pred == sub_y, b_pred == sub_y
        corrected = int((~a_correct & b_correct).sum())
        newly_wrong = int((a_correct & ~b_correct).sum())
        pvalue = 1.0 if corrected + newly_wrong == 0 else float(binomtest(min(corrected, newly_wrong), corrected + newly_wrong, .5).pvalue)
        delta = float(roc_auc_score(sub_y, b_score) - roc_auc_score(sub_y, a_score))
        real_mask = sub_y == 0
        a_real, b_real = a_pred[real_mask], b_pred[real_mask]
        real_fp_delta = float(b_real.mean() - a_real.mean())
        real_fp_removed = int((a_real & ~b_real).sum())
        real_fp_added = int((~a_real & b_real).sum())
        real_fp_p = 1.0 if real_fp_removed + real_fp_added == 0 else float(
            binomtest(min(real_fp_removed, real_fp_added), real_fp_removed + real_fp_added, .5).pvalue
        )
        real_rng = np.random.default_rng(SEED + sum(ord(ch) for ch in gen))
        real_delta_draws = np.empty(args.bootstrap)
        per_image_delta = b_real.astype(float) - a_real.astype(float)
        for draw in range(args.bootstrap):
            sampled = real_rng.integers(0, len(per_image_delta), len(per_image_delta))
            real_delta_draws[draw] = per_image_delta[sampled].mean()
        paired_rows.append({
            "baseline": args.baseline, "generator": gen,
            "scope": "strict_unseen" if gen in STRICT else "near_seen",
            "comparison": "A3_full-A0_original", "auc_delta": delta,
            "A0_wrong_A3_correct": corrected,
            "A0_correct_A3_wrong": newly_wrong,
            "exact_mcnemar_p": pvalue,
            "A0_real_fpr": float(a_real.mean()), "A3_real_fpr": float(b_real.mean()),
            "real_fpr_delta_A3_minus_A0": real_fp_delta,
            "real_fpr_delta_ci_low": float(np.quantile(real_delta_draws, .025)),
            "real_fpr_delta_ci_high": float(np.quantile(real_delta_draws, .975)),
            "A0_real_FP_to_A3_TN": real_fp_removed,
            "A0_real_TN_to_A3_FP": real_fp_added,
            "real_fpr_exact_mcnemar_p": real_fp_p,
        })

    ci = grouped_bootstrap(data, all_probs["A0_original"], all_probs["A3_full"], args.bootstrap, SEED)
    strict_deltas = [r["auc_delta"] for r in paired_rows if r["generator"] in STRICT]
    paired_rows.append({
        "baseline": args.baseline, "generator": "STRICT_MACRO",
        "scope": "strict_unseen_macro", "comparison": "mean per-generator A3_full-A0_original",
        "auc_delta": float(np.mean(strict_deltas)),
        "A0_wrong_A3_correct": "", "A0_correct_A3_wrong": "", "exact_mcnemar_p": "",
        "macro_definition": "unweighted mean of four generator-specific AUC differences; no pooled pseudo-independent sample",
    })
    ci_rows = []
    for gen, interval in ci.items():
        ci_rows.append({
            "baseline": args.baseline, "comparison": "A3_full-A0_original",
            "generator": gen, "bootstrap_repeats": args.bootstrap,
            "seed": SEED, "ci_low": interval[0], "ci_high": interval[1],
            "bootstrap_unit": "paired class-stratified cluster resampling: EvalGEN prompt IDs and independent Real COCO image IDs",
        })
    metrics_path = args.out / "tables"
    metrics_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics_path / f"{args.baseline}_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(metrics_path / f"{args.baseline}_comparisons.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(metrics_path / f"{args.baseline}_bootstrap_ci.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(args.out / "tables" / f"{args.baseline}_predictions.csv", index=False)
    result_meta = {
        "baseline": args.baseline, "scores_file": str(args.scores),
        "scores_sha256": sha256(args.scores), "model_file": str(freeze_path),
        "model_sha256": sha256(freeze_path), "models_seen_test": False,
        "test_images": int(data.id.nunique()), "metrics": rows,
        "comparisons": paired_rows, "bootstrap_ci": ci_rows,
    }
    (args.out / "tables" / f"{args.baseline}_result.json").write_text(json.dumps(result_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"baseline": args.baseline, "comparisons": paired_rows, "ci": ci_rows}, indent=2, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    fp = sub.add_parser("fit")
    fp.add_argument("--baseline", choices=["npr", "univfd", "rine4", "all"], required=True)
    fp.add_argument("--pilot", type=Path, required=True)
    fp.add_argument("--confirm", type=Path, required=True)
    fp.add_argument("--out", type=Path, required=True)
    ep = sub.add_parser("evaluate")
    ep.add_argument("--baseline", choices=["npr", "univfd", "rine4"], required=True)
    ep.add_argument("--scores", type=Path, required=True)
    ep.add_argument("--models", type=Path, required=True)
    ep.add_argument("--out", type=Path, required=True)
    ep.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()
    fit(args) if args.command == "fit" else evaluate(args)


if __name__ == "__main__":
    main()
