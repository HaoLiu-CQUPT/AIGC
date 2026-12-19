import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

COUNTS = ('N', 'real_n', 'fake_n', 'TN', 'FP', 'FN', 'TP')
RATES = ('ACC', 'AP', 'BACC', 'AUC', 'TNR', 'TPR', 'FPR', 'precision', 'F1')


def classify_metrics(labels, scores):
    assert np.isfinite(scores).all() and len(labels) == len(scores)
    tn, fp, fn, tp = map(int, np.bincount(2*labels+(scores>0), minlength=4))
    real, fake = tn+fp, tp+fn
    assert real and fake
    tnr, tpr = tn/real, tp/fake
    return dict(N=len(labels), real_n=real, fake_n=fake, TN=tn, FP=fp, FN=fn, TP=tp,
                ACC=(tn+tp)/len(labels), AP=float(average_precision_score(labels, scores)),
                BACC=(tnr+tpr)/2, AUC=float(roc_auc_score(labels, scores)), TNR=tnr, TPR=tpr, FPR=fp/real,
                precision=tp/(tp+fp) if tp+fp else 0.0, F1=2*tp/(2*tp+fp+fn))


def cells(labels, scores, generators=None):
    output = {'ALL': classify_metrics(labels, scores)}
    if generators is not None:
        for group in sorted(set(generators)):
            match = generators == group
            output[group] = classify_metrics(labels[match], scores[match])
        group_metrics = list(output.values())[1:]
        output['MACRO'] = {**{key: output['ALL'][key] for key in ('N', 'real_n', 'fake_n')},
                           **{key: None for key in ('TN', 'FP', 'FN', 'TP')},
                           **{key: float(np.mean([row[key] for row in group_metrics])) for key in RATES}}
    return output
