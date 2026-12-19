from pathlib import Path
import sys

from r07_common import CFG, ROOT, dump, metadata, verified

R21 = Path(CFG['r21'])
for module, checksum in CFG['upstream_module_sha256'].items():
    verified(R21/module, checksum)
# R21 uses the calling experiment's r07_common, loaded above.
sys.path.append(str(R21/'scripts'))

import numpy as np
import torch

from data import DA, OLD_SLOTS, configure_torch, dataset_inputs, scaler_for, transform
from development import assess, grouped_batches, save_model
from external import ALIGNED, NATIVE, OLD, metric_rows, token
from selection import AdaptiveConv, FIXED, NOVEL, QUALITIES, gather, supervised_contrast
from distance import rms_distances, select

METHOD = CFG['variants'][0]
REFERENCES = [(NATIVE, 0), (ALIGNED, 0), *((method, seed)
              for method in (OLD, 'fixed', 'feature_first') for seed in CFG['seeds'])]


def selected(distances, threshold):
    return select(distances, threshold, CFG['minimum_quality_gap'])


def quality_summary(picks, modes, thresholds, steps):
    gaps = np.diff(picks.astype('int64'), axis=1)
    return dict(images=len(picks), direct=int((modes == 0).sum()),
                alternate_path=int((modes == 1).sum()), lowered_threshold=int((modes == 2).sum()),
                mean_quality_gap=float(gaps.mean()), median_last_quality=float(np.median(75-picks[:, -1])),
                threshold_quantiles=np.quantile(thresholds, [0, .1, .5, .9, 1]).tolist(),
                step_quantiles=np.quantile(steps, [0, .1, .5, .9, 1]).tolist(),
                q_histogram={q:int(n) for q, n in zip(QUALITIES, np.bincount(picks.ravel(), minlength=36))})


def pack_candidates(old, novel, scaler):
    block = np.empty((len(old), len(QUALITIES)+1, old.shape[-1]), dtype='float32')
    block[:, 0] = old[:, 0]
    block[:, np.asarray(FIXED)+1] = old[:, 1:]
    block[:, np.asarray(NOVEL)+1] = novel
    return torch.from_numpy(transform(scaler, block)).to('cuda:0')


def development_reference(detector, indices, labels):
    upstream = Path(CFG['r08'])
    data = {key:None for key in REFERENCES}
    for row in metadata(upstream/'development_evaluation'/detector/'conditions.json'):
        method = OLD if row['method'] == 'r05_legacy_bce' else row['method']
        key = method, row['seed']
        if key in data:
            scores = np.load(verified(upstream/row['score_path'], row['score_sha256']))
            assert scores.shape == (55000,)
            data[key] = scores[indices]
    freeze = metadata(R21/'development_freeze.json')
    for row in metadata(verified(R21/'model_catalog.json', freeze['catalog_sha256'])):
        key = row['variant'], row['seed']
        if row['detector'] == detector and key in data:
            with np.load(verified(R21/row['task']/'validation.npz', row['files']['validation.npz'])) as saved:
                assert np.array_equal(saved['index'], indices) and np.array_equal(saved['label'], labels)
                data[key] = saved['score'].copy()
    assert all(value is not None and value.shape == labels.shape and np.isfinite(value).all() for value in data.values())
    return data


def external_reference(detector, dataset, indices, labels):
    source = R21/'evaluation'/detector/dataset
    receipt = metadata(source/'summary.json')
    name = 'scores_and_choices.npz'
    with np.load(verified(source/name, receipt['files'][name])) as saved:
        offsets = np.searchsorted(saved['index'], indices)
        assert np.array_equal(saved['index'][offsets], indices) and np.array_equal(saved['label'][offsets], labels)
        return {key:saved['score_'+token(key)][offsets] for key in REFERENCES}
