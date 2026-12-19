from pathlib import Path
import json

from r07_common import CFG, sha

R11_DETECTORS = {'univfd','rine4'}

def read(path):
    return json.loads(path.read_text())


def verified(path, digest):
    assert sha(path) == digest, path
    return path


def development(det):
    if det in R11_DETECTORS:
        base = Path(CFG['r07'])
        return base, base/'features'/det
    base = Path(CFG['r09' if det == 'dda' else 'r08'])
    folder = base/('features' if det == 'dda' else 'development_features')/det
    return base, folder


def external(det):
    if det in R11_DETECTORS:
        base = Path(CFG['r07_a01'])
        return base/'data_manifest.jsonl', base/'common_valid.npy', base/'features'/det, base/'external'/det
    base = Path(CFG['r09_a01' if det == 'dda' else 'r08'])
    if det == 'dda':
        return base/'data_manifest.jsonl', base/'common_valid.npy', base/'features'/det, base/'external'/det
    return (base/'external_manifest.jsonl', base/'external_common_valid.npy',
            base/'external_features'/det, base/'external_evaluation'/det)


def previous(det):
    return Path(CFG['r11' if det in R11_DETECTORS else 'r12'])


def previous_models(det):
    base = previous(det)
    freeze = read(base/'development_freeze.json')
    return {(r['method'],r['seed']):r for r in read(verified(base/'model_catalog.json',freeze['catalog_sha256']))
            if r['detector']==det and r['method'] in CFG['reused_variants']}


def evaluation_manifest_digest(det):
    if det in R11_DETECTORS or det=='dda':
        base = Path(CFG['r07_a01' if det in R11_DETECTORS else 'r09_a01'])
        return read(base/'sample_lock.json')['manifest_sha256']
    return read(Path(CFG['r08'])/'sample_lock.json')['external_manifest_sha256']
