import json
from pathlib import Path

import joblib
import numpy as np

from r07_common import CFG, ROOT, rows, sha

R15 = Path(CFG['r15'])
R17 = Path(CFG['r17'])
SLOTS = [0, *range(5, 13)]
SCOPES = ('dda_development_disjoint', 'external_overlap_excluded')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verified(path, digest):
    assert sha(path) == digest, path
    return path


def source_rows():
    sample = read(R15/'sample_lock.json')
    records = rows(verified(R15/'data_manifest.jsonl',sample['manifest_sha256']))
    common = read(R15/'common_valid_summary.json')
    valid = np.load(verified(R15/'common_valid.npy',common['sha256']))
    scopes = {}
    for scope in SCOPES:
        mask = np.load(verified(R15/'scope_masks'/f'{scope}.npy',sample['scope_masks'][scope]['sha256']))
        assert len(records) == len(mask) == len(valid)
        scopes[scope] = valid & mask
    return records, scopes


def dataset_rows(detector, dataset):
    assert detector in CFG['detectors'] and dataset == 'synthbuster'
    records, scopes = source_rows()
    return records, np.logical_or.reduce(list(scopes.values())), R15/'features'/detector


def residual_folder(detector, dataset='synthbuster'):
    return ROOT/'residual_features'/dataset/detector


def load_scaler(detector):
    receipt = read(ROOT/'preflight.json')['detectors'][detector]['scaler']
    return joblib.load(verified(Path(receipt['path']),receipt['sha256']))


def feature_block(original, selection, residual=None):
    if residual is None:
        return np.asarray(original[np.ix_(selection,SLOTS)])
    return np.concatenate([original[selection,:1],residual[selection]],axis=1)


def transform(scaler, features):
    return scaler.transform(features.reshape(-1,features.shape[-1])).reshape(features.shape).astype('float32')
