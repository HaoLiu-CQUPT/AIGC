import joblib
import numpy as np

from r07_common import CFG, ROOT, rows
from sources import development, external, read, verified
from pathlib import Path

R10 = Path(CFG['r10'])
DATASETS = ('dda_validation', 'a01', 'genimage')
SLOTS = [0, *range(5, 13)]


def reference_catalog():
    result = {}
    for scaler in CFG['scalers']:
        root = Path(CFG[scaler])
        freeze = read(root/'development_freeze.json')
        catalog = read(verified(root/'model_catalog.json', freeze['catalog_sha256']))
        for item in catalog:
            if item.get('method', CFG['baseline']) == CFG['baseline']:
                result[scaler, item['detector'], item['seed']] = item
    assert len(result) == len(CFG['scalers'])*len(CFG['seeds'])*len(CFG['detectors'])
    return result


def load_scaler(scaler, detector):
    receipt = read(ROOT/'preflight.json')['detectors'][detector]['scalers'][scaler]
    path = verified(Path(receipt['path']), receipt['sha256'])
    return path, joblib.load(path)


def source(detector, dataset):
    if dataset == 'dda_validation':
        root, folder = development(detector)
        return root/'data_manifest.jsonl', root/'common_valid.npy', folder
    if dataset == 'a01':
        return external(detector)[:3]
    return R10/'data_manifest.jsonl', R10/'common_valid.npy', R10/'features'/detector


def dataset_rows(detector, dataset):
    manifest, valid_path, folder = source(detector, dataset)
    receipt = read(ROOT/'preflight.json')['detectors'][detector]['datasets'][dataset]
    rr = rows(verified(manifest, receipt['manifest_sha256']))
    valid = np.load(verified(valid_path, receipt['valid_sha256']))
    if dataset == 'genimage':
        mask = R10/'scope_masks/dda_development_disjoint.npy'
        lock = read(R10/'sample_lock.json')
        valid &= np.load(verified(mask, lock['scope_mask_sha256']['dda_development_disjoint']))
    return rr, valid, folder


def residual_folder(detector, dataset):
    return ROOT/'residual_features'/dataset/detector


def residual_features(detector, dataset):
    folder = residual_folder(detector, dataset)
    receipt = read(folder/'completion.json')
    expected = read(ROOT/'preflight.json')['detectors'][detector]['datasets'][dataset]
    assert expected['manifest_sha256'] == receipt['manifest_sha256']
    features = np.load(folder/'features.npy', mmap_mode='r')
    assert features.shape == (expected['length'],8,CFG['detectors'][detector])
    valid = np.load(verified(folder/'valid.npy', receipt['valid_sha256']))
    return features, valid, receipt


def feature_block(original, selection, residual=None):
    if residual is None:
        return np.asarray(original[np.ix_(selection, SLOTS)])
    return np.concatenate([original[selection,:1], residual[selection]], axis=1)


def transform(scaler, features):
    return scaler.transform(features.reshape(-1, features.shape[-1])).reshape(features.shape).astype('float32')
