import hashlib
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np

from run_common import R10, R21, R25, R29, ROOT, read, rows, sha, verified


def verify_scripts(folder, names=None):
    files = read(folder/'code_lock.json')['files']
    for name, digest in files.items():
        if name.startswith('scripts/') and (names is None or name in names):
            verified(folder/name, digest)


verify_scripts(R29)
verify_scripts(R25, {'scripts/audit.py','scripts/score.py','scripts/old_framework.py'})
sys.path.append(str(R29/'scripts'))
from r07_common import CFG as FROZEN_PARAMS
from shared import ADAPTIVE, METHOD, Forwarder, dataset_inputs, original_logits
from evaluate import Search, adaptive_score, models_for, score
from data import aligned, configure_torch, paths, scaler_for

FROZEN_PARAMS['datasets']['genimage'] = 'dda_development_disjoint'
sys.path.append(str(R25/'scripts'))
import score as historical
from audit import DATA as AIGIBENCH, align, image_pair, pixel
from statistics_r21 import COUNTS, RATES, cells

NATIVE, ALIGNED, OLD = historical.NATIVE, historical.ALIGNED, historical.OLD
REFS = [(NATIVE,0),(ALIGNED,0),*((name, seed) for name in (OLD,'fixed','feature_first') for seed in FROZEN_PARAMS['seeds'])]


def score_key(method, seed):
    return f'score_{method}_{seed}'


@lru_cache(maxsize=1)
def bench_manifest():
    receipt = read(R25/'sample_lock.json')
    manifest = verified(R25/'data_manifest.jsonl',receipt['manifest_sha256'])
    return tuple(rows(manifest)), receipt


@lru_cache(maxsize=1)
def now_manifest():
    folder = ROOT/'audit'
    receipt = read(folder/'sample_lock.json')
    return tuple(rows(verified(folder/'aiginow_manifest.jsonl',receipt['manifest_sha256']))), receipt


def reference_file(dataset, detector):
    if dataset == 'genimage':
        base = R21/'evaluation'/detector/dataset
        name = 'scores_and_choices.npz'
        return verified(base/name, read(base/'summary.json')['files'][name])
    path = R25/'evaluation'/detector/'paired_scores_choices.npz'
    listed = read(ROOT/'scope_lock.json')['aigibench']['scores_sha256']
    return verified(path,listed[detector])


def inputs(dataset, detector):
    if dataset == 'genimage':
        records, valid, features, folder, receipt = dataset_inputs(detector,dataset)
        verified(folder/'features.npy',receipt['features_sha256'])
        return records, np.flatnonzero(valid), receipt, folder, features, original_logits(folder,len(records))
    if dataset == 'aigibench':
        records, receipt = bench_manifest()
        with np.load(reference_file(dataset, detector)) as saved:
            indices = saved['index']
            assert np.array_equal(saved['label'],[records[i]['label'] for i in indices])
        assert len(indices)==read(R25/'completion.json')['paired_rows']
    else:
        records, receipt = now_manifest()
        indices = np.arange(len(records))
    folder = paths(detector,'a01')[2]
    return records, indices, receipt, folder, None, None


def load_verified(row, compressed):
    if compressed:
        # Archives checks both the ZIP member byte hash and decoded/cropped pixel hash.
        return historical.source_images(row,compressed.get(row['archive']))
    raw = Path(row['source_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row['file_sha256'], row['id']
    native, upright = image_pair(raw)
    cropped = align(upright)
    assert pixel(cropped) == row['aligned_pixel_sha256'], row['id']
    return native, upright, cropped
