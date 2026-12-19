import json
from pathlib import Path

import joblib
import numpy as np

from r07_common import CFG, ROOT, rows, sha

UPSTREAM = Path(CFG['r17'])
ARCHIVE = Path(CFG['archive'])
SCOPE_NAMES = ('dda_development_disjoint','external_overlap_excluded')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verified(path,digest):
    assert sha(path)==digest, path
    return path


def records():
    sample = read(ROOT/'audit_lock.json')
    return rows(verified(ROOT/'data_manifest.jsonl',sample['manifest_sha256']))


def shard_ranges(size):
    step = CFG['shard_size']
    return [(i,min(i+step,size)) for i in range(0,size,step)]


def part_dir(detector,index):
    return ROOT/'features'/detector/f'part_{index:04d}'


def load_scaler(detector):
    note = read(ROOT/'preflight.json')['detectors'][detector]['scaler']
    return joblib.load(verified(Path(note['path']),note['sha256']))


def transform(scaler,features):
    return scaler.transform(features.reshape(-1,features.shape[-1])).reshape(features.shape).astype('float32')
