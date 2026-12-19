"""Reuse frozen scores and run missing GenImage add-on predictions on R10 features."""
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch

ROOT = Path(__file__).resolve().parents[1]
R10 = ROOT.with_name('R10_GenImage_frozen_comparison_20261105')
R11 = ROOT.with_name('R11_controlled_ablation_20261109_v2')
R12 = ROOT.with_name('R12_a01_full_ablation_extension_20261110')
R13 = ROOT.with_name('R13_a01_no_vae_supcon_20261110')
sys.path.insert(0, str(R13 / 'scripts'))
from r07_metrics import MEASURES, metrics
from r07_model import Model, input_layout
from sources import R11_DETECTORS, evaluation_manifest_digest, external

OLD = 'R05_full_framework'
COUNTS = ('N', 'real_n', 'fake_n', 'TN', 'FP', 'FN', 'TP')
METRICS = (*MEASURES, 'AP')
DETECTORS = {'dda': 'DDA', 'univfd': 'UnivFD', 'rine4': 'RINE',
             'fatformer': 'FatFormer', 'c2pclip': 'C2P-CLIP'}
METHODS = {
    'native_full': '原图原分类头',
    'tcn12_bce': '12 档差分 TCN · BCE',
    'tcn12_supcon': '12 档差分 TCN + Lsup',
    'tcn12_relative': '12 档差分 TCN + Lrel',
    'tcn8_bce': '八档差分 TCN · BCE',
    'tcn8_supcon': '八档差分 TCN + Lsup',
    'tcn8_relative': '八档差分 TCN + Lrel',
    'tcn12_no_vae_bce': '12 档差分 TCN 去 VAE · BCE',
    'tcn12_no_vae_supcon': '12 档差分 TCN 去 VAE + Lsup',
    'tcn8_no_vae_bce': '八档差分 TCN 去 VAE · BCE',
    'tcn8_no_vae_supcon': '八档差分 TCN 去 VAE + Lsup',
    OLD: 'R05 完整框架',
}
NEW_R13 = {'tcn12_no_vae_supcon', 'tcn8_no_vae_bce', 'tcn8_no_vae_supcon'}
SCOPES = {'official_full': 100000, 'dda_development_disjoint': 99991,
          'a01_exact_unseen_diagnostic': 11796}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(path, digest):
    assert sha(path) == digest, path
    return path


def load_rows(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def log(message):
    print(message, flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


@lru_cache
def catalog(folder):
    digest = read(folder / 'development_freeze.json')['catalog_sha256']
    return {(r['detector'], r['method'], r['seed']): r
            for r in read(verify(folder / 'model_catalog.json', digest))}


def frozen_models(det):
    merged = catalog(R11 if det in R11_DETECTORS else R12) | catalog(R13)
    models = {(m, s): r for (d, m, s), r in merged.items() if d == det and m in METHODS}
    assert len(models) == 30 and all(sum(m == name for m, _ in models) == 3
                                      for name in METHODS if name not in ('native_full', OLD))
    return models


def score_from_condition(root, condition):
    return np.load(verify(root / condition['score_path'], condition['score_sha256']))


def canonical(frame):
    frame['method'] = frame.method.replace({'R05_frozen_old_framework': OLD})
    return frame


def a01_inputs(det, models):
    manifest, validity, _, historical_scores = external(det)
    rr = load_rows(verify(manifest, evaluation_manifest_digest(det)))
    assert len(rr) == 152581 and np.load(validity).all()
    reference_ids = [r['id'] for r in load_rows(external('univfd')[0])]
    assert [r['id'] for r in rr] == reference_ids

    current = R13 / 'evaluation' / det
    prior = (R11 / 'evaluation/a01' if det in R11_DETECTORS else R12 / 'evaluation') / det
    previous_meta = read(prior / 'summary.json')
    table = pd.read_csv(verify(current / 'a01_metrics.csv',
                              read(current / 'summary.json')['files']['a01_metrics.csv']))
    prior_table = (pd.read_csv(verify(prior / 'metrics.csv', previous_meta['metrics_sha256']))
                   if det in R11_DETECTORS else
                   pd.read_csv(verify(prior / 'a01_metrics.csv', previous_meta['files']['a01_metrics.csv'])))
    table = pd.concat([table, prior_table[prior_table.method.isin(relative_methods())]], ignore_index=True)
    table = canonical(table)
    table['scope'] = 'historical_common'
    prior_score_hashes = previous_meta.get('scores', {})

    scores = {}
    for (method, seed), item in models.items():
        filename = f'{method}_seed{seed}_scores.npy'
        if method in NEW_R13:
            scores[method, seed] = np.load(current / f'a01_{filename}'), item['epoch']
        elif det in R11_DETECTORS:
            scores[method, seed] = np.load(verify(prior / filename, prior_score_hashes[filename])), item['epoch']
        elif method != 'tcn12_bce':
            scores[method, seed] = np.load(prior / f'a01_{filename}'), item['epoch']

    if det in R11_DETECTORS:
        for method, seed in table[['method', 'seed']].drop_duplicates().itertuples(index=False):
            if method not in ('native_full', OLD, 'native_aligned'):
                continue
            saved_name = 'R05_frozen_old_framework' if method == OLD else method
            name = f'{saved_name}_seed{seed}_scores.npy'
            epoch = table.loc[(table.method == method) & (table.seed == seed), 'epoch'].iloc[0]
            scores[method, seed] = np.load(verify(prior / name, prior_score_hashes[name])), epoch
    else:
        conditions = read(historical_scores / 'conditions.json')
        if det == 'dda':
            locked = read(manifest.parent / 'sample_lock.json')['dependencies']
            source = Path(read(R10 / 'config.json')['external_source'])
            old_root = Path(read(R10 / 'config.json')['source']) / 'external' / det
            indices = np.array([r['source_index'] for r in rr])
            raw_path = source / 'features' / det / 'raw_logits.npy'
            raw = np.load(verify(raw_path, locked[str(raw_path)]), mmap_mode='r')
            scores['native_full', 0] = raw[indices, 3], 0
            scores['native_aligned', 0] = raw[indices, 0], 0
            old_path = old_root / 'selected_model_scores.npy'
            old_scores = np.load(verify(old_path, locked[str(old_path)]), mmap_mode='r')
            old_conditions = old_root / 'conditions.json'
            for col, row in enumerate(read(verify(old_conditions, locked[str(old_conditions)]))):
                if str(row['size']) == '50000':
                    scores[OLD, row['seed']] = old_scores[indices, col], row['selected_epoch']
            for row in conditions:
                if row['variant'] == 'tcn12_bce':
                    key = ('tcn12_bce', row['seed'])
                    assert row['model_sha256'] == models[key]['hashes']['best_bacc.pt']
                    path = historical_scores / f'tcn12_bce_seed{row["seed"]}_scores.npy'
                    scores[key] = np.load(verify(path, row['scores_sha256'])), row['epoch']
        else:
            for row in conditions:
                method = OLD if row['method'] == 'r05_legacy_bce' else row['method']
                if method in ('native_full', 'native_aligned', OLD, 'tcn12_bce'):
                    scores[method, row['seed']] = score_from_condition(historical_scores.parents[1], row), row['epoch']
    return rr, {'historical_common': np.ones(len(rr), bool)}, scores, table


def relative_methods():
    return ('tcn12_relative', 'tcn8_relative')


def genimage_inputs(det, models, out):
    sample = read(R10 / 'sample_lock.json')
    rr = load_rows(verify(R10 / 'data_manifest.jsonl', sample['manifest_sha256']))
    valid = np.load(R10 / 'common_valid.npy')
    assert valid.shape == (len(rr),) and valid.all()
    scopes = {name: valid & np.load(verify(R10 / 'scope_masks' / f'{name}.npy',
                                         sample['scope_mask_sha256'][name])) for name in SCOPES}
    assert {name: int(mask.sum()) for name, mask in scopes.items()} == SCOPES
    folder = R10 / 'external' / det
    old = canonical(pd.read_csv(verify(folder / 'metrics.csv', read(folder / 'summary.json')['metrics_sha256'])))
    scores = {}
    for row in read(folder / 'conditions.json'):
        method = OLD if row['method'] == 'R05_frozen_old_framework' else row['method']
        if method not in ('native_full', 'native_aligned', OLD, 'tcn12_bce'):
            continue
        key = (method, row['seed'])
        if key in models:
            assert row['model_sha256'] == models[key]['hashes']['best_bacc.pt']
        scores[key] = score_from_condition(R10, row), row['epoch']

    missing = {key: item for key, item in models.items() if key not in scores}
    assert len(missing) == 27
    scores.update(infer_genimage(det, missing, len(rr), out))
    return rr, scopes, scores, old


def infer_genimage(det, missing, count, out):
    cfg = read(R13 / 'config.json')
    feature_folder = R10 / 'features' / det
    meta = read(feature_folder / 'completion.json')
    assert meta['model_unchanged'] and meta['valid'] == meta['N'] == count
    h = np.load(verify(feature_folder / 'features.npy', meta['features_sha256']), mmap_mode='r')
    dim = cfg['detectors'][det]
    assert h.shape == (count, 14, dim)
    device = 'cuda:0'
    stacks = defaultdict(list)
    scalers = {}
    scores = {key: np.empty(count, dtype=np.float32) for key in missing}
    for key, row in missing.items():
        task, hashes = Path(row['task']), row['hashes']
        method = key[0]
        qualities, slots = input_layout(method, cfg['qualities'], cfg['relative_low_qualities'])
        net = Model(dim, method, qualities)
        model = verify(task / 'best_bacc.pt', hashes['best_bacc.pt'])
        net.load_state_dict(torch.load(model, map_location='cpu', weights_only=True)['state_dict'])
        scaler_hash = hashes['scaler.joblib']
        scaler = verify(task / 'scaler.joblib', scaler_hash)
        if scaler_hash not in scalers:
            scalers[scaler_hash] = joblib.load(scaler)
        stacks[scaler_hash].append((key, tuple(slots), net.to(device).eval()))

    with torch.inference_mode():
        for start in range(0, count, 512):
            stop = min(start+512, count)
            batch = np.asarray(h[start:stop])
            for digest, models in stacks.items():
                scaler = scalers[digest]
                a = scaler.transform(batch.reshape(-1, dim)).reshape(batch.shape).astype(np.float32)
                full = torch.from_numpy(a).to(device)
                selected = {}
                for key, slots, net in models:
                    if slots not in selected:
                        selected[slots] = full[:, list(slots), :]
                    score = net(selected[slots])[0].cpu().numpy()
                    if start == 0:
                        probe = batch[:16, list(slots), :]
                        transformed = scaler.transform(probe.reshape(-1, dim)).reshape(probe.shape).astype(np.float32)
                        replay = net(torch.from_numpy(transformed).to(device))[0].cpu().numpy()
                        assert np.allclose(score[:16], replay, rtol=2e-5, atol=2e-5), key
                    scores[key][start:stop] = score
            if start % 10240 == 0 or stop == count:
                log(f'GENIMAGE_FORWARD {det} {stop}/{count} images across {len(scores)} frozen models')

    for (method, seed), score in scores.items():
        assert np.isfinite(score).all()
        np.save(out / f'genimage_{method}_seed{seed}_scores.npy', score)
    return {key: (score, missing[key]['epoch']) for key, score in scores.items()}


def add_ap(y, score, result):
    if result['real_n'] == 0 or result['fake_n'] == 0:
        return np.nan
    ap = average_precision_score(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    assert abs(ap + np.sum(np.diff(recall) * precision[:-1])) < 2e-13
    return float(ap)


def evaluate(dataset, det, rr, scopes, scores, previous, out):
    old = previous.set_index(['scope', 'method', 'seed', 'group'], verify_integrity=True)
    y = np.array([r['label'] for r in rr])
    g = np.array([r['generator'] for r in rr])
    groups = {name: g == name for name in sorted(set(g))}
    assert len(groups) == (17 if dataset == 'a01' else 8)
    records, checked = [], 0
    assert len(scores) == 35
    for scope, mask in scopes.items():
        masks = {'ALL': mask} | {name: mask & cell for name, cell in groups.items()}
        for (method, seed), (score, epoch) in scores.items():
            assert score.shape == y.shape and np.isfinite(score).all()
            detail = []
            keys = dict(dataset=dataset, scope=scope, detector=det, method=method, seed=seed,
                        epoch=int(epoch), threshold_logit=0)
            for name, cell in masks.items():
                yy, ss = y[cell], score[cell]
                m = metrics(yy, ss)
                assert np.array_equal(np.bincount(2*yy+(ss>0), minlength=4),
                                      [m[key] for key in ('TN','FP','FN','TP')])
                m['AP'] = add_ap(yy, ss, m)
                detail.append(dict(keys, group=name, **m))
            macro = dict(keys, group='MACRO', **dict.fromkeys(COUNTS))
            for key in METRICS:
                values = [r[key] for r in detail[1:] if np.isfinite(r[key])]
                macro[key] = float(np.mean(values)) if values else np.nan
            for row in [*detail, macro]:
                key = (scope, method, seed, row['group'])
                if key in old.index:
                    saved = old.loc[key]
                    assert int(saved.epoch) == int(epoch), (det, dataset, key, saved.epoch, epoch)
                    vals = [row[k] if row[k] is not None else np.nan for k in (*COUNTS, *MEASURES)]
                    assert np.allclose(vals, saved[list(COUNTS)+MEASURES].astype(float).to_numpy(),
                                       atol=2e-12, rtol=0, equal_nan=True), (det, dataset, key)
                    checked += 1
                else:
                    assert dataset == 'genimage' and method not in ('native_full', 'native_aligned', OLD, 'tcn12_bce'), key
                records.append(row)
    frame = pd.DataFrame(records)
    lookup = frame.set_index(['scope','method','seed','group'], verify_integrity=True)
    paired = []
    for row in frame.itertuples(index=False):
        if not row.seed:
            continue
        for ref, seed in [('native_full', 0), (OLD, row.seed)]:
            if ref == row.method:
                continue
            baseline = lookup.loc[row.scope, ref, seed, row.group]
            paired.append({k: getattr(row, k) for k in ('dataset','scope','detector','method','seed','group')}
                          | {'reference': ref}
                          | {f'delta_{k}': getattr(row, k)-baseline[k] for k in (*COUNTS, *METRICS)})
    frame.to_csv(out / f'{dataset}_metrics.csv', index=False)
    pd.DataFrame(paired).to_csv(out / f'{dataset}_paired.csv', index=False)
    log(f'VERIFIED {dataset} {det}: {len(frame)} metric rows, {checked} matched historical rows')
    return {'rows': len(frame), 'historical_rows_verified': checked, 'paired': len(paired)}


def main():
    dataset, det = sys.argv[1:]
    assert det in DETECTORS and dataset in ('a01','genimage')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = ROOT / 'evaluation' / det
    out.mkdir(parents=True, exist_ok=True)
    models = frozen_models(det)
    args = a01_inputs(det, models) if dataset == 'a01' else genimage_inputs(det, models, out)
    result = evaluate(dataset, det, *args, out)
    file_names = [f'{dataset}_metrics.csv', f'{dataset}_paired.csv']
    score_names = sorted(p.name for p in out.glob(f'{dataset}_*_scores.npy'))
    write_json(out / f'{dataset}_summary.json', dict(result, status='COMPLETE',
               files={name: sha(out / name) for name in (*file_names, *score_names)}))


if __name__ == '__main__':
    main()
