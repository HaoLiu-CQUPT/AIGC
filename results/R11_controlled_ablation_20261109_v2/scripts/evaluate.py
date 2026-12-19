from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import torch

from preflight import read
from r07_common import CFG, ROOT, SOURCE, dump, lock, rows, sha
from r07_legacy import ResponseModel
from r07_metrics import MEASURES, metrics
from r07_model import Model, input_layout

COUNTS = ['N', 'real_n', 'fake_n', 'TN', 'FP', 'FN', 'TP']
OLD = 'R05_frozen_old_framework'


def verified(path, digest):
    assert sha(path) == digest, path
    return path


def infer(net, model, scaler, features, indices, slots=None):
    net.load_state_dict(torch.load(model, map_location='cpu')['state_dict'])
    net.to('cuda:0').eval()
    scaler = joblib.load(scaler)
    result = np.full(len(features), np.nan, dtype=np.float32)

    def predict(ix):
        h = np.asarray(features[ix] if slots is None else features[np.ix_(ix, slots)])
        x = scaler.transform(h.reshape(-1, h.shape[-1])).reshape(h.shape).astype(np.float32)
        return net(torch.from_numpy(x).to('cuda:0'))[0].cpu().numpy()

    with torch.inference_mode():
        for start in range(0, len(indices), 512):
            ix = indices[start:start+512]
            result[ix] = predict(ix)
        probe = indices[:16]
        assert np.allclose(result[probe], predict(probe), atol=2e-5, rtol=2e-5)
    return result


def main():
    lock()
    dataset, det = sys.argv[1:]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = Path(CFG['development'])
    cache = {'dda_validation': dev, 'a01': Path(CFG['a01_cache']),
             'genimage': Path(CFG['genimage_cache'])}[dataset]
    dim = CFG['detectors'][det]
    sample = read(cache/'sample_lock.json')
    rr = rows(verified(cache/'data_manifest.jsonl', sample['manifest_sha256']))
    y = np.array([r['label'] for r in rr])
    valid = np.load(cache/'common_valid.npy')
    assert len(valid) == len(rr) == sample['rows']
    assert valid.all(), 'Unexpected changes in the historical sample mask'
    gen = None
    scopes = {'historical_common': valid}
    if dataset == 'dda_validation':
        valid &= np.array([r['role'] == 'validation' for r in rr])
        assert valid.sum() == 5000
        scopes = {'dda_validation': valid}
    else:
        gen = np.array([r['generator'] for r in rr])
        assert len(set(gen)) == (17 if dataset == 'a01' else 8)
    if dataset == 'genimage':
        scopes = {
            name: valid & np.load(verified(cache/'scope_masks'/f'{name}.npy', digest))
            for name, digest in sample['scope_mask_sha256'].items()
        }
        assert {k: int(v.sum()) for k, v in scopes.items()} == {
            'official_full': 100000, 'dda_development_disjoint': 99991,
            'a01_exact_unseen_diagnostic': 11796,
        }
    good = np.flatnonzero(valid)
    out = ROOT/'evaluation'/dataset/det
    out.mkdir(parents=True, exist_ok=True)
    by_condition = {}
    score_hashes = {}

    def collect(method, seed, score, epoch=0):
        assert score.shape == y.shape and np.isfinite(score[good]).all()
        path = out/f'{method}_seed{seed}_scores.npy'
        np.save(path, score)
        score_hashes[path.name] = sha(path)
        for scope, mask in scopes.items():
            groups = {'ALL': mask}
            if gen is not None:
                groups.update({g: mask & (gen == g) for g in sorted(set(gen))})
            summary = {}
            for g, m in groups.items():
                values = metrics(y[m], score[m])
                assert values['N'] == sum(values[k] for k in ('TN', 'FP', 'FN', 'TP'))
                summary[g] = dict(dataset=dataset, scope=scope, detector=det, method=method,
                                  seed=seed, epoch=epoch, group=g, threshold_logit=0, **values)
            if gen is not None:
                cells = [summary[g] for g in groups if g != 'ALL']
                macro = dict(summary['ALL'], group='MACRO',
                             generator_cells_with_both_classes=sum(r['real_n'] > 0 and r['fake_n'] > 0 for r in cells))
                for key in MEASURES:
                    finite = [r[key] for r in cells if np.isfinite(r[key])]
                    macro[key] = float(np.mean(finite)) if finite else np.nan
                macro.update(dict.fromkeys(COUNTS))
                summary['MACRO'] = macro
            by_condition[scope, method, seed] = summary

    r05_dir = SOURCE/'external'/det
    r05_rows = read(r05_dir/'conditions.json')
    old_conditions = {r['seed']: (i, r) for i, r in enumerate(r05_rows) if str(r['size']) == '50000'}
    if dataset == 'genimage':
        saved_conditions = {(r['method'], r['seed']): r for r in read(cache/'external'/det/'conditions.json')}
        for method, seed in [('native_full', 0), ('native_aligned', 0), *((OLD, s) for s in CFG['seeds'])]:
            r = saved_conditions[method, seed]
            if seed:
                assert r['model_sha256'] == old_conditions[seed][1]['model_sha256']
            collect(method, seed, np.load(verified(cache/r['score_path'], r['score_sha256'])), r['epoch'])
    else:
        raw_root = SOURCE if dataset == 'dda_validation' else Path(CFG['external_source'])
        raw_path = raw_root/'features'/det/'raw_logits.npy'
        if dataset == 'a01':
            verified(raw_path, sample['dependencies'][str(raw_path)])
            verified(r05_dir/'conditions.json', sample['dependencies'][str(r05_dir/'conditions.json')])
            score_path = r05_dir/'selected_model_scores.npy'
            old_scores = np.load(verified(score_path, sample['dependencies'][str(score_path)]), mmap_mode='r')
            source_indices = np.array([r['source_index'] for r in rr])
        else:
            source_indices = np.array([r['R05_index'] for r in rr])
            source_rows = rows(SOURCE/'data_manifest.jsonl')
            assert all(source_rows[i]['label'] == r['label'] and source_rows[i]['role'] == r['role']
                       for i, r in zip(source_indices, rr))
            source_dir = SOURCE/'features'/det
            verified(raw_path, read(source_dir/'summary.json')['raw_array_sha256'])
            feat_path = source_dir/'features.npy'
            verified(feat_path, sample['dependencies'][str(feat_path)])
            old_features = np.asarray(np.load(feat_path, mmap_mode='r')[source_indices[good], :3, :])
            freeze_r05 = read(SOURCE/'selection_freeze.json')['sha256']
        raw = np.load(raw_path, mmap_mode='r')
        for slot, method in [(3, 'native_full'), (0, 'native_aligned')]:
            collect(method, 0, raw[source_indices, slot])
        for seed, (col, condition) in old_conditions.items():
            path = verified(Path(condition['model']), condition['model_sha256'])
            if dataset == 'dda_validation':
                task = path.parent
                result_path = task/'result.json'
                r = read(verified(result_path, freeze_r05[result_path.relative_to(SOURCE).as_posix()]))
                scaler = verified(task/'scaler.joblib', r['scaler_sha256'])
                assert r['model_sha256'] == condition['model_sha256']
                assert r['selected_epoch'] == condition['selected_epoch']
                score = np.full(len(rr), np.nan)
                score[good] = infer(ResponseModel(dim, 'pre_x_concat'), path, scaler,
                                    old_features, np.arange(len(good)))
            else:
                score = old_scores[source_indices, col]
            collect(OLD, seed, score, condition['selected_epoch'])

    freeze = read(ROOT/'development_freeze.json')
    catalog = read(verified(ROOT/'model_catalog.json', freeze['catalog_sha256']))
    catalog = [r for r in catalog if r['detector'] == det]
    if dataset != 'dda_validation':
        folder = cache/'features'/det
        fmeta = read(folder/'completion.json')
        features = np.load(verified(folder/'features.npy', fmeta['features_sha256']), mmap_mode='r')
        assert features.shape == (len(rr), 14, dim)
    if dataset == 'a01':
        cached = {(r['variant'], r['seed']): r for r in read(cache/'external'/det/'conditions.json')}
    for item in catalog:
        method, seed, epoch = item['method'], item['seed'], item['epoch']
        task, hashes = Path(item['task']), item['hashes']
        if dataset == 'dda_validation':
            data = np.load(verified(task/'validation_predictions_bacc.npz', hashes['validation_predictions_bacc.npz']))
            assert np.array_equal(data['index'], good) and np.array_equal(data['label'], y[good])
            score = np.full(len(rr), np.nan)
            score[good] = data['score']
        elif dataset == 'a01' and item['reused']:
            r = cached[method, seed]
            assert r['model_sha256'] == hashes['best_bacc.pt'] and r['epoch'] == epoch
            path = cache/'external'/det/f'{method}_seed{seed}_scores.npy'
            score = np.load(verified(path, r['scores_sha256']))
        else:
            qualities, slots = input_layout(method, CFG['qualities'], CFG['relative_low_qualities'])
            score = infer(Model(dim, method, qualities),
                          verified(task/'best_bacc.pt', hashes['best_bacc.pt']),
                          verified(task/'scaler.joblib', hashes['scaler.joblib']), features, good, slots)
        collect(method, seed, score, epoch)
        print('EVALUATED', dataset, det, method, seed, flush=True)

    diff = []
    for (scope, method, seed), group_rows in by_condition.items():
        if method in ['native_full', 'native_aligned']:
            continue
        refs = dict.fromkeys(['native_full', OLD, *CFG['paired_controls'].get(method, [])])
        for ref in refs:
            if ref == method:
                continue
            ref_rows = by_condition[scope, ref, 0 if ref == 'native_full' else seed]
            for g, row in group_rows.items():
                base = ref_rows[g]
                diff.append({k: row[k] for k in ['dataset', 'scope', 'detector', 'method', 'seed', 'group']}
                            | dict(reference=ref)
                            | {'delta_'+k: row[k]-base[k] if row[k] is not None else None
                               for k in MEASURES+COUNTS})
    records = [r for group_rows in by_condition.values() for r in group_rows.values()]
    pd.DataFrame(records).to_csv(out/'metrics.csv', index=False)
    pd.DataFrame(diff).to_csv(out/'paired_differences.csv', index=False)
    dump(out/'summary.json', dict(status='COMPLETE', dataset=dataset, detector=det,
                                 models=len(catalog), scope_counts={k: int(v.sum()) for k, v in scopes.items()},
                                 scores=score_hashes, metrics_sha256=sha(out/'metrics.csv'),
                                 differences_sha256=sha(out/'paired_differences.csv')))


if __name__ == '__main__':
    main()
