from argparse import ArgumentParser
from pathlib import Path
import time

from r07_common import A01, CFG, ROOT, SOURCE, dump, lock, metadata, sha, verified
from data import OLD_SLOTS, R10, configure_torch, dataset_inputs, forward_selected, frozen_adapter, loader, scaler_for, transform
from selection import AdaptiveConv, FIXED, NOVEL, gather
from statistics_r21 import COUNTS, RATES, cells

import numpy as np
import pandas as pd
import torch

NATIVE = 'native_full'
ALIGNED = 'native_aligned'
OLD = 'R05_full_framework'


def prior_r11(detector, dataset):
    folder = Path(CFG['r11'])/'evaluation'/dataset/detector
    files = metadata(folder/'summary.json')['scores']
    scores = {}
    for method, seed in [(NATIVE, 0), (ALIGNED, 0), *((OLD, seed) for seed in CFG['seeds'])]:
        stored = 'R05_frozen_old_framework' if method == OLD else method
        name = f'{stored}_seed{seed}_scores.npy'
        if name in files:
            scores[method, seed] = np.load(verified(folder/name, files[name]))
    return scores


def references(detector, dataset, records):
    if dataset == 'a01' and detector in ('univfd', 'rine4'):
        return prior_r11(detector, dataset)
    if dataset == 'a01' and detector == 'dda':
        upstream = Path(CFG['r09_a01'])
        pinned = metadata(upstream/'sample_lock.json')['dependencies']
        source_indices = np.asarray([row['source_index'] for row in records])
        native = A01/'features'/detector/'raw_logits.npy'
        raw = np.load(verified(native, pinned[str(native)]), mmap_mode='r')
        conditions = SOURCE/'external'/detector/'conditions.json'
        score_path = conditions.with_name('selected_model_scores.npy')
        scores = np.load(verified(score_path, pinned[str(score_path)]), mmap_mode='r')
        result = {(NATIVE, 0):raw[source_indices, 3], (ALIGNED, 0):raw[source_indices, 0]}
        for col, row in enumerate(metadata(verified(conditions, pinned[str(conditions)]))):
            if str(row['size']) == '50000':
                result[OLD, row['seed']] = scores[source_indices, col]
        return result
    root = R10 if dataset == 'genimage' else Path(CFG['r08'])
    folder = root/('external' if dataset == 'genimage' else 'external_evaluation')/detector
    result = {}
    for condition in metadata(folder/'conditions.json'):
        method = condition['method']
        if method in ('r05_legacy_bce', 'R05_frozen_old_framework'):
            method = OLD
        if method in (NATIVE, ALIGNED, OLD):
            result[method, condition['seed']] = np.load(verified(root/condition['score_path'], condition['score_sha256']))
    return result


def models_for(detector):
    freeze = metadata(ROOT/'development_freeze.json')
    assert freeze['status'] == 'FROZEN' and freeze['trained_tasks'] == len(CFG['detectors'])*len(CFG['variants'])*len(CFG['seeds'])
    models = {}
    for entry in metadata(verified(ROOT/'model_catalog.json', freeze['catalog_sha256'])):
        if entry['detector'] != detector:
            continue
        model_path = verified(ROOT/entry['task']/'best_bacc.pt', entry['files']['best_bacc.pt'])
        saved = torch.load(model_path, map_location='cpu', weights_only=True)
        assert entry['selected_epoch'] == saved['epoch']
        variant, seed = saved['variant'], saved['seed']
        net = AdaptiveConv(CFG['detectors'][detector], variant)
        net.load_state_dict(saved['model'])
        models[variant, seed] = (net.to('cuda:0').eval(), saved['light_center'], saved['light_scale'])
    assert len(models) == len(CFG['seeds'])*len(CFG['variants'])
    return models


def tensor(scaler, array):
    return torch.from_numpy(transform(scaler, array)).to('cuda:0')


@torch.inference_mode()
def score_batch(batch, detector, adapter, models, scaler, historical):
    ids = np.asarray([index for index, *_ in batch])
    fixed_old = historical[np.ix_(ids, OLD_SLOTS)]
    fixed = tensor(scaler, fixed_old)
    original = fixed[:, 0]
    quality_scores, selections = {}, {}
    descriptors = np.stack([light for _, light, _, _ in batch])
    light_models = {key: item for key, item in models.items() if key[0] == 'light_first'}
    picks_per_model = {}
    for key, (model, center, scale) in light_models.items():
        light = descriptors.copy()
        light[:, :, 1:] = (light[:, :, 1:]-np.asarray(center, dtype='float32'))/np.asarray(scale, dtype='float32')
        picks, _ = model.select(original, light=torch.from_numpy(light).to('cuda:0'))
        picks_per_model[key] = picks
    choices = [value.cpu().numpy() for value in picks_per_model.values()]
    light_jobs = [(index, slot, views[slot]) for location, (index, _, views, _) in enumerate(batch)
                  for slot in sorted(set(np.concatenate([choice[location] for choice in choices]).tolist()))]
    light_vectors = forward_selected(detector, adapter, light_jobs)
    for key, picks in picks_per_model.items():
        quality_ids = picks.cpu().numpy()
        selected = np.stack([np.stack([light_vectors[index, slot] for slot in row]) for index, row in zip(ids, quality_ids)])
        model = models[key][0]
        scores, _ = model.classify(original, tensor(scaler, selected), picks)
        quality_scores[key], selections[key] = scores.cpu().numpy(), (75-quality_ids).astype('uint8')
    late_jobs = [(index, slot, views[slot]) for index, _, views, _ in batch for slot in NOVEL]
    late_vectors = forward_selected(detector, adapter, late_jobs)
    dimension = CFG['detectors'][detector]
    candidates = torch.empty((len(batch), 36, dimension), dtype=torch.float32, device='cuda:0')
    candidates[:, list(FIXED)] = fixed[:, 1:]
    novel = np.stack([np.stack([late_vectors[index, slot] for slot in NOVEL]) for index in ids])
    candidates[:, list(NOVEL)] = tensor(scaler, novel)
    for key, (model, _, _) in models.items():
        if key[0] == 'light_first':
            continue
        picks, _ = model.select(original, candidates=candidates if key[0] == 'feature_first' else None)
        selected = gather(candidates, picks) if key[0] == 'feature_first' else fixed[:, 1:]
        scores, _ = model.classify(original, selected, picks)
        quality_scores[key], selections[key] = scores.cpu().numpy(), (75-picks.cpu().numpy()).astype('uint8')
    assert all(np.isfinite(value).all() for value in quality_scores.values())
    assert all(np.all(np.diff(value.astype(int), axis=1) < 0) for value in selections.values())
    return ids, quality_scores, selections, len(light_jobs), len(late_jobs)


def token(key):
    return f'{key[0]}_{key[1]}'


def metric_rows(detector, dataset, indices, records, values):
    labels = np.asarray([records[index]['label'] for index in indices], dtype='int64')
    generator = None if dataset == 'dda_validation' else np.asarray([records[index]['generator'] for index in indices])
    scope = CFG['datasets'].get(dataset, dataset)
    return labels, [dict(detector=detector, dataset=dataset, scope=scope, method=method, seed=seed, group=group,
                         threshold_logit=0, **data) for (method, seed), score in values.items()
                    for group, data in cells(labels, score, generator).items()]


def paired(frame):
    lookup = frame.set_index(['method', 'seed', 'group'])
    output = []
    for row in frame.itertuples(index=False):
        if row.method not in CFG['variants']:
            continue
        refs = [(NATIVE, 0), (OLD, row.seed), (ALIGNED, 0)]
        if row.method != 'fixed':
            refs.append(('fixed', row.seed))
        for name, seed in refs:
            if (name, seed, row.group) not in lookup.index:
                continue
            reference = lookup.loc[(name, seed, row.group)]
            assert row.N == reference.N
            delta = {f'delta_{metric}':getattr(row, metric)-reference[metric] for metric in (*COUNTS, *RATES)}
            output.append(dict(detector=row.detector, dataset=row.dataset, scope=row.scope, group=row.group,
                               method=row.method, seed=row.seed, reference=name, reference_seed=seed, **delta))
    return pd.DataFrame(output)


def evaluate(detector, dataset):
    start = time.monotonic()
    records, mask, historical, folder, receipt = dataset_inputs(detector, dataset)
    ids = np.flatnonzero(mask)
    reference = references(detector, dataset, records)
    assert len(reference) == 2+len(CFG['seeds']) and all(len(value)==len(records) for value in reference.values())
    upstream = Path(CFG['r17'])/'evaluation'/detector
    name = f'{dataset}_scores.npz'
    with np.load(verified(upstream/name, metadata(upstream/'summary.json')['files'][name])) as identity:
        assert np.array_equal(identity['index'], ids)
        assert np.array_equal(identity['label'], [records[index]['label'] for index in ids])
    models = models_for(detector)
    adapter, scaler = frozen_adapter(detector, folder), scaler_for(detector)
    out = ROOT/'evaluation'/detector/dataset
    out.mkdir(parents=True, exist_ok=True)
    width = CFG['shard_rows']
    seen, failures, forward_counts = 0, [], np.zeros(2, dtype='int64')
    collected, selected = {key: [] for key in models}, {key: [] for key in models}
    common = []
    files = lambda offset: (out/f'shard_{offset//width:05d}.npz', out/f'shard_{offset//width:05d}.json')

    def consume(offset):
        archive, receipt_path = files(offset)
        receipt = metadata(receipt_path)
        with np.load(verified(archive, receipt['sha256'])) as saved:
            common.append(saved['indices'])
            for key in models:
                collected[key].append(saved['score_'+token(key)])
                selected[key].append(saved['q_'+token(key)])
        failures.extend(receipt['failures'])
        forward_counts[:] += receipt['forwards']
        return receipt['seen']

    while seen < len(ids) and files(seen)[1].is_file():
        seen += consume(seen)
    shard_score, shard_quality = {key: [] for key in models}, {key: [] for key in models}
    shard_ids, shard_fails, shard_counts = [], [], np.zeros(2, dtype='int64')
    pending, offset = 0, seen
    for batch in loader(records, ids[seen:], adapter, include_fixed=True):
        pending += len(batch)
        ready = [entry for entry in batch if entry[-1] is None]
        shard_fails.extend(dict(index=index, id=records[index]['id'], error=error) for index, _, _, error in batch if error is not None)
        if ready:
            indices, scores, choices, light, late = score_batch(ready, detector, adapter, models, scaler, historical)
            shard_ids.append(indices)
            shard_counts += [light, late]
            for key in models:
                shard_score[key].append(scores[key])
                shard_quality[key].append(choices[key])
        if pending == width or offset+pending == len(ids):
            archive, receipt_path = files(offset)
            payload = {'indices':np.concatenate(shard_ids) if shard_ids else np.empty(0, dtype='int64')}
            for key in models:
                payload['score_'+token(key)] = np.concatenate(shard_score[key]) if shard_ids else np.empty(0, dtype='float32')
                payload['q_'+token(key)] = np.concatenate(shard_quality[key]) if shard_ids else np.empty((0, 8), dtype='uint8')
            np.savez_compressed(archive, **payload)
            dump(receipt_path, dict(sha256=sha(archive), seen=pending, failures=shard_fails, forwards=shard_counts.tolist()))
            offset += consume(offset)
            shard_ids.clear()
            shard_fails.clear()
            shard_counts[:] = 0
            for key in models:
                shard_score[key].clear()
                shard_quality[key].clear()
            pending = 0
            progress = dict(detector=detector, dataset=dataset, done=offset, total=len(ids), failures=len(failures),
                            light_and_late_new_forwards=forward_counts.tolist(), seconds=time.monotonic()-start)
            dump(out/'progress.json', progress)
            print('EXTERNAL', progress, flush=True)
    adapter.assert_unchanged()
    eligible = np.concatenate(common)
    assert np.array_equal(eligible, np.setdiff1d(ids, [entry['index'] for entry in failures]))
    scores = {**{key:np.concatenate(arrays) for key, arrays in collected.items()},
              **{key:value[eligible] for key, value in reference.items()}}
    labels, metrics = metric_rows(detector, dataset, eligible, records, scores)
    frame = pd.DataFrame(metrics)
    frame.to_csv(out/'metrics.csv', index=False)
    paired(frame).to_csv(out/'paired.csv', index=False)
    np.savez_compressed(out/'scores_and_choices.npz', index=eligible, label=labels,
                        **{f'score_{token(key)}':score for key, score in scores.items()},
                        **{f'q_{token(key)}':np.concatenate(value) for key, value in selected.items()})
    counts = {token(key):np.bincount(np.concatenate(value).flatten(), minlength=76)[40:76].tolist() for key, value in selected.items()}
    dump(out/'summary.json', dict(status='COMPLETE', dataset=dataset, detector=detector, models=len(models),
         scope_counts=dict(source=len(records), locked=len(ids), common=len(eligible)), exclusions=failures,
         q_histogram_ascending_Q40_to_Q75=counts, manifest_sha256=receipt['manifest_sha256'],
         physical_light_forwards=forward_counts[0].item(), logical_light_forwards_per_seed=8*len(eligible),
         physical_additional_late_forwards=forward_counts[1].item(), logical_late_forwards=36*len(eligible),
         seconds=time.monotonic()-start, files={name:sha(out/name) for name in ('metrics.csv', 'paired.csv', 'scores_and_choices.npz')}))


if __name__ == '__main__':
    lock()
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('detector', choices=list(CFG['detectors']))
    parser.add_argument('dataset', choices=list(CFG['datasets']))
    arguments = parser.parse_args()
    evaluate(arguments.detector, arguments.dataset)
