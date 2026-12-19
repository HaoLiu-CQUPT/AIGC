from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from r07_common import CFG, ROOT, dump, sha
from sources import development, read, verified


def fit_active_scaler(detector, features, train_rows, slots, manifest_hash, feature_hash):
    assert len(train_rows) == CFG['train_target'] == 50_000
    assert list(slots) == [0, *range(5, 13)]
    folder = ROOT / 'scalers'
    folder.mkdir(exist_ok=True)
    path = folder / f'{detector}.joblib'
    receipt = folder / f'{detector}.json'
    metadata = dict(detector=detector, fit_images=len(train_rows), fit_vectors=len(train_rows)*len(slots),
                    features_sha256=feature_hash, manifest_sha256=manifest_hash,
                    fit_split='DDA train', fit_views=['x', *[f'J{q}' for q in CFG['relative_low_qualities']]],
                    fit_slots=list(slots), fitting='StandardScaler.partial_fit, block size 1024 images')
    if receipt.is_file():
        saved = read(receipt)
        assert all(saved[k] == v for k, v in metadata.items()), detector
        return path, joblib.load(verified(path, saved['scaler_sha256']))

    start = time.monotonic()
    scaler = StandardScaler()
    for offset in range(0, len(train_rows), 1024):
        selection = train_rows[offset:offset+1024]
        block = np.asarray(features[np.ix_(selection, slots)]).reshape(-1, features.shape[-1])
        assert np.isfinite(block).all(), (detector, offset)
        scaler.partial_fit(block)
    assert int(scaler.n_samples_seen_) == metadata['fit_vectors']
    assert np.isfinite(scaler.mean_).all() and (scaler.scale_ > 0).all()
    source, _ = development(detector)
    previous_path = source / 'tasks' / detector / f"tcn12_bce_seed{CFG['seeds'][0]}" / 'scaler.joblib'
    previous = joblib.load(previous_path)
    scaled_shift = np.abs((scaler.mean_-previous.mean_)/previous.scale_)
    scale_ratio = scaler.scale_/previous.scale_
    temporary = path.with_suffix('.incoming')
    joblib.dump(scaler, temporary)
    temporary.replace(path)
    dump(receipt, dict(metadata, scaler_sha256=sha(path), historical_scaler_sha256=sha(previous_path),
                       fit_seconds=time.monotonic()-start,
                       median_abs_mean_shift_old_sd=float(np.median(scaled_shift)),
                       max_abs_mean_shift_old_sd=float(np.max(scaled_shift)),
                       scale_ratio_quantiles=np.quantile(scale_ratio,[0,.1,.5,.9,1]).tolist()))
    print('SCALER_FIT', detector, metadata['fit_vectors'], flush=True)
    return path, scaler
