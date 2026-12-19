"""严格 logit > 0 判假。标签 0 为真图，1 为假图。"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classify_metrics(labels, logits):
    """计算单个鉴伪器在一个样本集合上的指标，要求同时包含两类。"""
    labels, scores = np.asarray(labels), np.asarray(logits)
    if labels.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Expected matching vectors of labels and finite logits")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Both real (0) and fake (1) labels are required")

    cells = 2 * labels.astype(np.int64) + (scores > 0)
    tn, fp, fn, tp = map(int, np.bincount(cells, minlength=4))
    real, fake = tn + fp, fn + tp
    tnr, tpr = tn / real, tp / fake
    return {
        "N": len(labels), "real_n": real, "fake_n": fake,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "ACC": (tn + tp) / len(labels),
        "BACC": (tnr + tpr) / 2,
        "AUC": float(roc_auc_score(labels, scores)),
        "AP": float(average_precision_score(labels, scores)),
        "TNR": tnr, "TPR": tpr, "FPR": fp / real,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn),
    }


def by_generator(labels, logits, generators):
    """分别输出各生成器、等权 MACRO 和合并样本 ALL。"""
    labels, logits, generators = map(np.asarray, (labels, logits, generators))
    if generators.shape != labels.shape:
        raise ValueError("Expected one generator per sample")
    pooled = classify_metrics(labels, logits)
    groups = {}
    for name in sorted(set(generators)):
        if name in {"ALL", "MACRO"}:
            raise ValueError("Reserved generator name")
        mask = generators == name
        groups[name] = classify_metrics(labels[mask], logits[mask])

    macro = {}
    for key in pooled:
        if key in {"TN", "FP", "FN", "TP"}:
            macro[key] = None
        elif key in {"N", "real_n", "fake_n"}:
            macro[key] = pooled[key]
        else:
            macro[key] = float(np.mean([row[key] for row in groups.values()]))
    return {"ALL": pooled, **groups, "MACRO": macro}
