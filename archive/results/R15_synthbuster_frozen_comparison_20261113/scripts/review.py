"""Independently recalculate paired results from saved logits without running models."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from r07_common import ROOT, dump, rows, sha
from audit import GENERATORS, read
from r14_evaluate import COUNTS, DETECTORS, METHODS, METRICS, OLD

KEY = ['scope', 'detector', 'method', 'seed', 'group']


def check(row, y, score):
    pred = score > 0
    tn, fp, fn, tp = np.bincount(y*2+pred, minlength=4)
    assert tuple(row[k] for k in COUNTS) == (len(y), tn+fp, fn+tp, tn, fp, fn, tp)
    tnr, tpr = tn/(tn+fp), tp/(tp+fn)
    expected = {
        'AUC': roc_auc_score(y,score),
        'AP': average_precision_score(y,score),
        'ACC': (tn+tp)/len(y), 'BACC': (tnr+tpr)/2,
        'TNR': tnr, 'TPR': tpr, 'FPR': fp/(tn+fp),
        'precision': tp/(tp+fp) if tp+fp else np.nan,
        'F1': 2*tp/(2*tp+fp+fn),
    }
    assert np.allclose([row[k] for k in METRICS], [expected[k] for k in METRICS],
                       rtol=0, atol=2e-12, equal_nan=True)


def main():
    receipt = read(ROOT/'completion.json')
    for name, digest in receipt['files'].items():
        assert sha(ROOT/name) == digest
    sample = read(ROOT/'sample_lock.json')
    assert sha(ROOT/'data_manifest.jsonl') == sample['manifest_sha256']
    manifest = rows(ROOT/'data_manifest.jsonl')
    validity = read(ROOT/'common_valid_summary.json')
    assert sha(ROOT/'common_valid.npy') == validity['sha256']
    valid = np.load(ROOT/'common_valid.npy')
    masks = {}
    for scope, info in sample['scope_masks'].items():
        path = ROOT/'scope_masks'/f'{scope}.npy'
        assert sha(path) == info['sha256']
        masks[scope] = np.load(path) & valid
    y = np.asarray([r['label'] for r in manifest], dtype=int)
    gens = np.asarray([r['generator'] for r in manifest])
    full = pd.read_csv(ROOT/'per_seed_generator_metrics.csv').set_index(KEY,verify_integrity=True)
    paired = pd.read_csv(ROOT/'paired_differences.csv')
    fields = (*COUNTS,*METRICS)
    cells_checked = macros_checked = 0
    for det in DETECTORS:
        folder = ROOT/'evaluation'/det
        detail = receipt['receipts'][det]
        for name, digest in detail['files'].items():
            assert sha(folder/name) == digest
        with np.load(folder/'scores.npz') as scores:
            assert len(scores.files) == 35
            for scope, valid_scope in masks.items():
                assert valid_scope.sum() == detail['scopes'][scope]
                for name in scores.files:
                    method, _, seed = name.rpartition('_seed')
                    seed = int(seed)
                    assert method in METHODS or method == 'native_aligned'
                    assert np.isfinite(scores[name][valid]).all()
                    records = []
                    for group in ('ALL', *GENERATORS):
                        keep = valid_scope if group == 'ALL' else valid_scope & ((y == 0) | (gens == group))
                        cell = full.loc[scope,det,method,seed,group]
                        check(cell,y[keep],scores[name][keep])
                        cells_checked += 1
                        if group != 'ALL':
                            records.append(cell[list(METRICS)].astype(float).to_numpy())
                    macro = full.loc[scope,det,method,seed,'MACRO']
                    assert macro[list(COUNTS)].isna().all()
                    expected = pd.DataFrame(records).mean().to_numpy()
                    assert np.allclose(macro[list(METRICS)].astype(float).to_numpy(), expected,
                                       rtol=0,atol=2e-12,equal_nan=True)
                    macros_checked += 1
    for row in paired.itertuples(index=False):
        left = full.loc[row.scope,row.detector,row.method,row.seed,row.group]
        right = full.loc[row.scope,row.detector,row.reference,0 if row.reference == 'native_full' else row.seed,row.group]
        expected = (left[list(fields)]-right[list(fields)]).astype(float).to_numpy()
        observed = np.asarray([getattr(row,'delta_'+k) for k in fields],float)
        assert np.allclose(observed,expected,rtol=0,atol=2e-12,equal_nan=True)
    assert cells_checked + macros_checked == receipt['metric_rows']
    assert len(paired) == receipt['paired_rows']
    dump(ROOT/'independent_review.json',dict(status='PASSED',generator_and_pooled_cells=cells_checked,
                                             macro_rows=macros_checked,paired_rows=len(paired)))


if __name__ == '__main__':
    main()
