from pathlib import Path
import json

from r07_common import CFG, sha


def read(path):
    return json.loads(path.read_text())


def verified(path, digest):
    assert sha(path) == digest, path
    return path


def development(det):
    base = Path(CFG['r09' if det == 'dda' else 'r08'])
    folder = base/('features' if det == 'dda' else 'development_features')/det
    return base, folder


def external(det):
    base = Path(CFG['r09_a01' if det == 'dda' else 'r08'])
    if det == 'dda':
        return base/'data_manifest.jsonl', base/'common_valid.npy', base/'features'/det, base/'external'/det
    return (base/'external_manifest.jsonl', base/'external_common_valid.npy',
            base/'external_features'/det, base/'external_evaluation'/det)
