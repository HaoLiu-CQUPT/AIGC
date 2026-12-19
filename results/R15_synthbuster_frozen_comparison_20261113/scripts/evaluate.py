"""Score frozen models and evaluate shared-real cells and unique-image pooled totals."""
from collections import defaultdict
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from r07_common import CFG, ROOT, dump, lock, rows, sha
from r07_legacy import ResponseModel
from r07_model import Model, input_layout
from r07_metrics import metrics
from r14_evaluate import COUNTS, METRICS, OLD, read, verify
from audit import GENERATORS


def model_scores(catalog, features, good, dim):
    device = 'cuda:0'
    stacks = defaultdict(list)
    scalers = {}
    scores = {}
    for item in catalog:
        key = (item['method'], item['seed'], item['epoch'])
        method = key[0]
        if item['legacy_state_dict']:
            net = ResponseModel(dim, 'pre_x_concat')
            slots = [0, 1+CFG['qualities'].index(80), 13]
        elif method == OLD:
            net, slots = Model(dim, 'single_j80', CFG['qualities']), list(range(14))
        else:
            qualities, slots = input_layout(method, CFG['qualities'], CFG['relative_low_qualities'])
            net = Model(dim, method, qualities)
        ckpt = verify(Path(item['checkpoint']), item['model_sha256'])
        net.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True)['state_dict'])
        path = verify(Path(item['scaler']), item['scaler_sha256'])
        digest = item['scaler_sha256']
        if digest not in scalers:
            scalers[digest] = joblib.load(path)
        stacks[digest].append((key, tuple(slots), net.to(device).eval()))
        scores[key] = np.full(len(features), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for off in range(0, len(good), 384):
            ix = good[off:off+384]
            batch = features[ix]
            for digest, models in stacks.items():
                scaler = scalers[digest]
                transformed = scaler.transform(batch.reshape(-1, dim)).reshape(batch.shape).astype(np.float32)
                full = torch.from_numpy(transformed).to(device)
                selected = {}
                for key, slots, net in models:
                    if slots not in selected:
                        selected[slots] = full[:, list(slots)]
                    score = net(selected[slots])[0].cpu().numpy()
                    if off == 0:
                        probe = batch[:16, list(slots)]
                        direct = scaler.transform(probe.reshape(-1, dim)).reshape(probe.shape).astype(np.float32)
                        replay = net(torch.from_numpy(direct).to(device))[0].cpu().numpy()
                        assert np.allclose(score[:16], replay, atol=2e-5, rtol=2e-5), key
                    scores[key][ix] = score
    return scores


def evaluate(det, manifest, scopes, scores):
    y = np.array([r['label'] for r in manifest], dtype=int)
    g = np.array([r['generator'] for r in manifest])
    records = []
    for scope, mask in scopes.items():
        assert mask.any()
        masks = {'ALL': mask}
        for name in GENERATORS:
            masks[name] = mask & ((y == 0) | (g == name))
            n_real = int((masks[name] & (y == 0)).sum())
            assert n_real > 0 and int((masks[name] & (y == 1)).sum()) == n_real
        for (method, seed, epoch), score in scores.items():
            keys = dict(dataset='synthbuster', scope=scope, detector=det, method=method,
                        seed=seed, epoch=epoch, threshold_logit=0)
            cells = []
            for name, cell in masks.items():
                yy, ss = y[cell], score[cell]
                result = metrics(yy, ss)
                assert np.array_equal(np.bincount(2*yy+(ss>0), minlength=4),
                                      [result[k] for k in ('TN','FP','FN','TP')])
                result['AP'] = average_precision_score(yy, ss)
                cells.append(dict(keys, group=name, **result))
            macro = dict(keys, group='MACRO', **dict.fromkeys(COUNTS))
            for metric in METRICS:
                values = [c[metric] for c in cells[1:] if np.isfinite(c[metric])]
                macro[metric] = float(np.mean(values)) if values else np.nan
            records.extend([*cells, macro])
    frame = pd.DataFrame(records)
    lookup = frame.set_index(['scope', 'method', 'seed', 'group'], verify_integrity=True)
    paired = []
    for row in frame.itertuples(index=False):
        if row.seed == 0:
            continue
        for ref, seed in [('native_full', 0), (OLD, row.seed)]:
            if ref == row.method:
                continue
            baseline = lookup.loc[row.scope, ref, seed, row.group]
            paired.append({k: getattr(row,k) for k in ('dataset','scope','detector','method','seed','group')}
                          | {'reference':ref}
                          | {f'delta_{k}': getattr(row,k)-baseline[k] for k in (*COUNTS,*METRICS)})
    for column in COUNTS:
        frame[column] = frame[column].astype('Int64')
        for row in paired:
            field = f'delta_{column}'
            if np.isfinite(row[field]):
                row[field] = int(row[field])
    diff = pd.DataFrame(paired)
    for column in COUNTS:
        diff[f'delta_{column}'] = diff[f'delta_{column}'].astype('Int64')
    return frame, diff


def main():
    lock()
    det = sys.argv[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    samples = read(ROOT/'sample_lock.json')
    manifest = rows(verify(ROOT/'data_manifest.jsonl', samples['manifest_sha256']))
    common = read(ROOT/'common_valid_summary.json')
    valid = np.load(verify(ROOT/'common_valid.npy', common['sha256']))
    scopes = {scope: valid & np.load(verify(ROOT/'scope_masks'/f'{scope}.npy', meta['sha256']))
              for scope, meta in samples['scope_masks'].items()}
    freeze = read(ROOT/'model_freeze.json')
    catalog = [r for r in read(verify(ROOT/'selected_checkpoint_catalog.json', freeze['catalog_sha256']))
               if r['detector'] == det]
    folder = ROOT/'features'/det
    meta = read(folder/'completion.json')
    assert meta['model_unchanged']
    features = np.load(verify(folder/'features.npy', meta['features_sha256']), mmap_mode='r')
    raw = np.load(verify(folder/'logits.npy', meta['logits_sha256']))
    scores = {('native_full',0,0):raw[:,14], ('native_aligned',0,0):raw[:,0]}
    scores.update(model_scores(catalog, features, np.flatnonzero(valid), CFG['detectors'][det]))
    assert len(scores) == 35 and all(np.isfinite(s[valid]).all() for s in scores.values())
    out = ROOT/'evaluation'/det
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'scores.npz', **{f'{method}_seed{seed}': score
                                            for (method,seed,_),score in scores.items()})
    frame, paired = evaluate(det, manifest, scopes, scores)
    frame.to_csv(out/'metrics.csv', index=False)
    paired.to_csv(out/'paired_differences.csv', index=False)
    dump(out/'summary.json', dict(status='COMPLETE', models=len(scores), metrics_rows=len(frame),
                                  paired_rows=len(paired), scopes={k:int(v.sum()) for k,v in scopes.items()},
                                  files={name:sha(out/name) for name in ('scores.npz','metrics.csv','paired_differences.csv')}))


if __name__ == '__main__':
    main()
