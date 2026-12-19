import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


RUN = Path(__file__).resolve().parents[1]
SPEC = json.loads((RUN/'config.json').read_text())
UPSTREAM = RUN.with_name(SPEC['upstream'])
SOURCE_DETECTOR = SPEC['source_detector']
TARGET = SPEC['target_detector']
VARIANT = SPEC['variant']
SEEDS = SPEC['seeds']
STRICT = 'DDA_AB_DDA_scaler'
DIAGNOSTIC = 'DDA_AB_RINE_scaler'
TARGET_AB = 'RINE_trained_AB'

for root, filenames in ((RUN, ('config.json', 'protocol.md', 'scripts/pipeline.py')),
                        (UPSTREAM, ('config.json', 'scripts/r07_common.py', 'scripts/data.py',
                                    'scripts/selection.py', 'scripts/external.py', 'scripts/statistics_r21.py'))):
    digests = json.loads((root/'code_lock.json').read_text())['files']
    for filename in filenames:
        assert hashlib.sha256((root/filename).read_bytes()).hexdigest() == digests[filename], filename
sys.path.insert(0, str(UPSTREAM/'scripts'))

from r07_common import CFG, dump, metadata, sha, utc, verified
from data import DA, OLD_SLOTS, dataset_inputs, scaler_for, transform, upstream
from external import ALIGNED, NATIVE, OLD, prior_r11
from selection import AdaptiveConv
from statistics_r21 import COUNTS, RATES, cells
import numpy as np
import pandas as pd
import torch


def state(stage, **details):
    dump(RUN/'status.json', dict(stage=stage, utc=utc(), **details))
    print(stage, details, flush=True)


def load_model(item):
    path = verified(UPSTREAM/item['task']/'best_bacc.pt', item['files']['best_bacc.pt'])
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert (saved['epoch'], saved['seed'], saved['variant']) == (item['selected_epoch'], item['seed'], VARIANT)
    model = AdaptiveConv(CFG['detectors'][item['detector']], VARIANT)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval().requires_grad_(False)


def predict_views(array, scaler, models):
    views = torch.from_numpy(transform(scaler, array))
    assert torch.isfinite(views).all()
    original, jpegs = views[:, 0], views[:, 1:]
    picks, _ = next(iter(models.values())).select(original)
    return {seed: model.classify(original, jpegs, picks)[0].numpy() for seed, model in models.items()}


@torch.inference_mode()
def score_dataset(vectors, indices, jobs):
    computed = {name: {seed: np.empty(len(indices), dtype=np.float32) for seed in models}
                for name, (scaler, models) in jobs.items()}
    batch_size = SPEC['batch_size']
    for start in range(0, len(indices), batch_size):
        part = slice(start, start+batch_size)
        array = vectors[np.ix_(indices[part], OLD_SLOTS)]
        for name, (scaler, models) in jobs.items():
            for seed, values in predict_views(array, scaler, models).items():
                computed[name][seed][part] = values
    return computed


def replay_check(computed, saved):
    assert np.isfinite(computed).all() and np.isfinite(saved).all()
    np.testing.assert_allclose(computed, saved, rtol=2e-5, atol=2e-4)
    return dict(max_abs_logit_error=float(np.max(np.abs(computed-saved))),
                decisions_changed=int(np.count_nonzero((computed>0) != (saved>0))))


def references(scope, records, indices, labels, models, receipts):
    if scope == DA:
        scores = {key: values[indices] for key, values in prior_r11(TARGET, DA).items()}
        for seed in SEEDS:
            entry = models[TARGET, seed]
            file = verified(UPSTREAM/entry['task']/'validation.npz', entry['files']['validation.npz'])
            with np.load(file) as saved:
                np.testing.assert_array_equal(saved['index'], indices)
                np.testing.assert_array_equal(saved['label'], labels)
                scores[TARGET_AB, seed] = saved['score']
        return scores
    folder = UPSTREAM/'evaluation'/TARGET/scope
    receipt = receipts[scope, TARGET]
    assert receipt['status'] == 'COMPLETE'
    filename = 'scores_and_choices.npz'
    with np.load(verified(folder/filename, receipt['files'][filename])) as saved:
        np.testing.assert_array_equal(saved['index'], indices)
        np.testing.assert_array_equal(saved['label'], labels)
        fixed_qualities = np.asarray(CFG['fixed_qualities'])
        for seed in SEEDS:
            assert np.all(saved[f'q_fixed_{seed}'] == fixed_qualities)
        originals = {(name, 0): saved[f'score_{name}_0'] for name in (NATIVE, ALIGNED)}
        old = {(OLD, seed): saved[f'score_{OLD}_{seed}'] for seed in SEEDS}
        target = {(TARGET_AB, seed): saved[f'score_fixed_{seed}'] for seed in SEEDS}
    return {**originals, **old, **target}


def evaluate(scope, models, source_scaler, target_scaler, receipts):
    records, valid, features, _, receipt = dataset_inputs(TARGET, scope)
    if scope == DA:
        valid &= np.array([row['role'] == 'validation' for row in records])
    else:
        assert receipts[scope, TARGET]['manifest_sha256'] == receipt['manifest_sha256']
    indices = np.flatnonzero(valid)
    labels = np.asarray([records[index]['label'] for index in indices], dtype=np.int64)
    generators = None if scope == DA else np.asarray([records[index]['generator'] for index in indices])
    scores = references(scope, records, indices, labels, models, receipts)
    expected = {(method, seed) for method in (NATIVE, ALIGNED) for seed in (0,)}
    expected |= {(method, seed) for method in (OLD, TARGET_AB) for seed in SEEDS}
    assert scores.keys() == expected
    source = {seed: load_model(models[SOURCE_DETECTOR, seed]) for seed in SEEDS}
    target = {seed: load_model(models[TARGET, seed]) for seed in SEEDS}
    computed = score_dataset(features, indices, {STRICT:(source_scaler, source),
                             DIAGNOSTIC:(target_scaler, source), TARGET_AB:(target_scaler, target)})
    replay = {str(seed): replay_check(computed[TARGET_AB][seed], scores[TARGET_AB, seed]) for seed in SEEDS}
    for method in (STRICT, DIAGNOSTIC):
        scores.update({(method, seed): logits for seed, logits in computed[method].items()})
    assert all(values.shape == labels.shape and np.isfinite(values).all() for values in scores.values())
    full = {key: cells(labels, values, generators) for key, values in scores.items()}
    rows = [dict(dataset=scope, detector=TARGET, method=method, seed=seed, group=group,
                 threshold_logit=SPEC['threshold_logit'], **metrics)
            for (method, seed), groups in full.items() for group, metrics in groups.items()]
    deltas = []
    for method in (STRICT, DIAGNOSTIC):
        for seed in SEEDS:
            for group, translated in full[method, seed].items():
                for reference, refseed in ((NATIVE, 0), (ALIGNED, 0), (OLD, seed), (TARGET_AB, seed)):
                    control = full[reference, refseed][group]
                    assert all(translated[key] == control[key] for key in COUNTS[:3])
                    columns = {f'delta_{key}': None if translated[key] is None else translated[key]-control[key]
                               for key in (*RATES, *COUNTS[3:])}
                    deltas.append(dict(dataset=scope, detector=TARGET, group=group, method=method, seed=seed,
                                       reference=reference, reference_seed=refseed, **columns))
    path = RUN/'evaluation'/scope
    path.mkdir(parents=True, exist_ok=True)
    archive = path/'scores.npz'
    np.savez_compressed(archive, index=indices, label=labels,
                        **{f'{method}_{seed}': values for (method, seed), values in scores.items()})
    summary = dict(n=len(indices), true_n=int((labels==0).sum()), fake_n=int((labels==1).sum()),
                   generators=0 if generators is None else len(set(generators)), new_exclusions=0,
                   scope_exclusions=0 if scope == DA else len(records)-len(indices), replay=replay,
                   manifest_sha256=receipt['manifest_sha256'], features_sha256=receipt['features_sha256'],
                   scores_sha256=sha(archive))
    dump(path/'summary.json', summary)
    return rows, deltas, summary


def source_replay(models, scaler):
    records, valid, features, _, _ = dataset_inputs(SOURCE_DETECTOR, DA)
    indices = np.flatnonzero(valid & np.asarray([row['role'] == 'validation' for row in records]))
    labels = [records[index]['label'] for index in indices]
    nets = {seed: load_model(models[SOURCE_DETECTOR, seed]) for seed in SEEDS}
    computed = score_dataset(features, indices, {'source':(scaler, nets)})['source']
    replay = {}
    for seed in SEEDS:
        item = models[SOURCE_DETECTOR, seed]
        with np.load(verified(UPSTREAM/item['task']/'validation.npz', item['files']['validation.npz'])) as saved:
            np.testing.assert_array_equal(saved['index'], indices)
            np.testing.assert_array_equal(saved['label'], labels)
            replay[str(seed)] = replay_check(computed[seed], saved['score'])
    return replay


def main():
    assert SPEC['threshold_logit'] == 0 and CFG['detectors'][SOURCE_DETECTOR] == CFG['detectors'][TARGET] == 1024
    assert CFG['seeds'] == SEEDS and CFG['fixed_qualities'] == list(range(75, 39, -5))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dump(RUN/'launch.json', dict(pid=os.getpid(), utc=utc(), code_lock_sha256=sha(RUN/'code_lock.json')))
    state('PREFLIGHT')
    start = time.monotonic()
    freeze = metadata(UPSTREAM/'development_freeze.json')
    assert freeze['status'] == 'FROZEN' and freeze['trained_tasks'] == 45
    catalog = metadata(verified(UPSTREAM/'model_catalog.json', freeze['catalog_sha256']))
    models = {(item['detector'], item['seed']): item for item in catalog
              if item['variant'] == VARIANT and item['detector'] in (SOURCE_DETECTOR, TARGET)}
    assert models.keys() == {(detector, seed) for detector in (SOURCE_DETECTOR, TARGET) for seed in SEEDS}
    completion = metadata(UPSTREAM/'completion.json')
    assert completion['status'] == 'COMPLETE'
    receipts = {(item['dataset'], item['detector']): item for item in completion['external']}
    source_scaler, target_scaler = scaler_for(SOURCE_DETECTOR), scaler_for(TARGET)
    assert source_scaler.n_features_in_ == target_scaler.n_features_in_ == 1024
    names = ('training_details.csv', 'epoch_metrics.csv', 'historical_r05_dev_fpr5.csv')
    for name in names:
        upstream_file = verified(UPSTREAM/name, completion['files'][name])
        frame = pd.read_csv(upstream_file)
        if name == 'historical_r05_dev_fpr5.csv':
            selected = frame[(frame.detector == TARGET) & (frame.group == 'MACRO')]
        else:
            variant_column = 'variant' if name == 'training_details.csv' else 'method'
            selected = frame[frame.detector.isin([SOURCE_DETECTOR, TARGET]) & (frame[variant_column] == VARIANT)]
        assert len(selected)
        selected.to_csv(RUN/name, index=False)
    shutil.copyfile(UPSTREAM/'protocol.md', RUN/'r21_source_protocol.md')
    dump(RUN/'preflight.json', dict(source_detector=SOURCE_DETECTOR, target_detector=TARGET,
         cpu_threads=torch.get_num_threads(), new_training_runs=0, same_detector_source_replay=source_replay(models, source_scaler),
         models=list(models.values()), scalers={det:upstream()[det]['scalers']['r16'] for det in (SOURCE_DETECTOR, TARGET)}))
    metrics, deltas, summaries = [], [], {}
    for scope in SPEC['scopes']:
        state('EVALUATING', scope=scope)
        rows, comparisons, summaries[scope] = evaluate(scope, models, source_scaler, target_scaler, receipts)
        metrics.extend(rows)
        deltas.extend(comparisons)
    frame, paired = pd.DataFrame(metrics), pd.DataFrame(deltas)
    frame.to_csv(RUN/'per_seed_group_metrics.csv', index=False)
    paired.to_csv(RUN/'per_seed_paired_differences.csv', index=False)
    frame.groupby(['dataset','detector','group','method'], sort=False)[list(RATES)].mean().reset_index().to_csv(
        RUN/'mean_metrics.csv', index=False)
    paired.groupby(['dataset','detector','group','method','reference'], sort=False)[
        [f'delta_{name}' for name in RATES]].mean().reset_index().to_csv(RUN/'mean_paired_differences.csv', index=False)
    files = [name for name in RUN.glob('*.csv')] + [RUN/'preflight.json']
    dump(RUN/'completion.json', dict(status='COMPLETE', seconds=round(time.monotonic()-start, 2), scopes=summaries,
                                    training_runs=0, files={name.name:sha(name) for name in files}))
    state('COMPLETE')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('FAILED', error=f'{type(error).__name__}: {error}')
        raise
