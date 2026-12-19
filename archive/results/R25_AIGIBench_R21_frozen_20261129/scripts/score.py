"""Run R21 and R05 frozen models on a locked, resumable AIGIBench manifest."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

from audit import DATA, ROOT, align, dump, image_pair, metadata, pixel, rows, sha

R21 = ROOT.parent/'R21_adaptive_jpeg8_20261124'
R10 = ROOT.parent/'R10_GenImage_frozen_comparison_20261105'
RUN = metadata(ROOT/'config.json')
sys.path[1:1] = [str(R21/'scripts'), str(R10/'scripts')]
from r07_common import CFG, lock as r21_lock, verified
from data import compress, configure_torch, frozen_adapter, paths, scaler_for, transform
from selection import AdaptiveConv, FIXED, QUALITIES, gather

import joblib
import numpy as np
from PIL import Image
import torch

VARIANTS = ('fixed', 'feature_first')
NATIVE = 'native_full'
ALIGNED = 'native_aligned'
OLD = 'R05_full_framework'
SEEDS = CFG['seeds']
OLD_QUALITIES = metadata(R10/'config.json')['qualities']


def token(method, seed):
    return f'{method}_{seed}'


def save_npz(path, payload):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **payload)
    temp.replace(path)


def check_run():
    for name, digest in metadata(ROOT/'code_lock.json')['files'].items():
        verified(ROOT/name, digest)


def adapter_for(detector):
    # The same contract as R21, including detector checkpoint, transform and libjpeg.
    _, _, folder = paths(detector, 'a01')
    return frozen_adapter(detector, folder)


@lru_cache(maxsize=1)
def catalogs():
    source = metadata(R21/'development_freeze.json')
    assert source['status'] == 'FROZEN' and source['trained_tasks'] == 45
    r21_path = verified(R21/'model_catalog.json', source['catalog_sha256'])
    r21 = [row for row in metadata(r21_path) if row['variant'] in VARIANTS]
    r05_lock = metadata(R10/'model_freeze.json')
    old_path = verified(R10/'selected_checkpoint_catalog.json', r05_lock['catalog_sha256'])
    r05 = [row for row in metadata(old_path) if row['method']=='R05_frozen_old_framework'
           and row['detector'] in CFG['detectors']]
    assert len(r21) == 30 and len(r05) == 15
    for row in r21:
        verified(R21/row['task']/'best_bacc.pt', row['files']['best_bacc.pt'])
    for row in r05:
        verified(Path(row['checkpoint']), row['model_sha256'])
        verified(Path(row['scaler']), row['scaler_sha256'])
        verified(Path(row['training_result']), row['training_result_sha256'])
    return r21, r05


def new_models(detector):
    models = {}
    for row in catalogs()[0]:
        if row['detector'] != detector:
            continue
        key = row['variant'], row['seed']
        assert key not in models and row['status'] == 'COMPLETE'
        saved = torch.load(R21/row['task']/'best_bacc.pt', weights_only=True, map_location='cpu')
        assert key == (saved['variant'], saved['seed']) and row['selected_epoch'] == saved['epoch']
        model = AdaptiveConv(CFG['detectors'][detector], row['variant'])
        model.load_state_dict(saved['model'])
        models[key] = model.eval().requires_grad_(False).to('cuda:0')
    assert set(models) == {(method, seed) for method in VARIANTS for seed in SEEDS}
    return models


def legacy_models(detector):
    files = metadata(R10/'code_lock.json')['files']
    for name in ('r07_legacy.py', 'r07_model.py'):
        verified(R10/'scripts'/name, files[f'scripts/{name}'])
    from r07_model import Model
    from r07_legacy import ResponseModel
    result = {}
    dimension = CFG['detectors'][detector]
    for row in catalogs()[1]:
        if row['detector'] != detector:
            continue
        legacy = row['legacy_state_dict']
        assert legacy == (detector in ('dda', 'univfd', 'rine4'))
        model = (ResponseModel(dimension, 'pre_x_concat') if legacy else
                 Model(dimension, 'single_j80', OLD_QUALITIES))
        saved = torch.load(row['checkpoint'], weights_only=True, map_location='cpu')
        model.load_state_dict(saved['state_dict'])
        result[row['seed']] = (model.eval().requires_grad_(False).to('cuda:0'), joblib.load(row['scaler']), legacy)
    assert set(result) == set(SEEDS)
    return result


def baseline_image(detector, native, upright):
    # Matches the native-full image orientation rule used by the prior external runs.
    return upright if detector == 'dda' else native


def source_images(record, archive):
    raw = archive.read(record['member'])
    assert hashlib.sha256(raw).hexdigest() == record['file_sha256'], record['id']
    native, upright = image_pair(raw)
    aligned = align(upright)
    assert pixel(aligned) == record['aligned_pixel_sha256'], record['id']
    return native, upright, aligned


def feature_batches(adapter, inputs):
    logits, vectors = [], []
    for offset in range(0, len(inputs), CFG['inference_batch'][adapter.det]):
        batch = torch.stack(inputs[offset:offset+CFG['inference_batch'][adapter.det]]).to('cuda:0')
        score, feature = adapter.forward(batch)
        logits.append(score.flatten().cpu().numpy())
        vectors.append(feature.cpu().numpy())
    logits, vectors = np.concatenate(logits), np.concatenate(vectors)
    assert np.isfinite(logits).all() and np.isfinite(vectors).all(), adapter.det
    return logits, vectors


@torch.inference_mode()
def predict_new(features, scaler, models):
    raw = torch.from_numpy(transform(scaler, features)).to('cuda:0')
    original, candidates = raw[:, 0], raw[:, 1:]
    result = {}
    for (variant, seed), model in models.items():
        picks, _ = model.select(original, candidates=candidates if variant == 'feature_first' else None)
        selected = gather(candidates, picks) if variant == 'feature_first' else candidates[:, list(FIXED)]
        scores, _ = model.classify(original, selected, picks)
        result['score_'+token(variant, seed)] = scores.cpu().numpy()
        result['q_'+token(variant, seed)] = (75-picks.cpu().numpy()).astype('uint8')
        assert np.isfinite(result['score_'+token(variant, seed)]).all()
        assert np.all(np.diff(result['q_'+token(variant, seed)].astype('int16'), axis=1) < 0)
    return result


@torch.inference_mode()
def predict_old(features, models):
    result = {}
    for seed, (net, scaler, legacy) in models.items():
        scaled = torch.from_numpy(transform(scaler, features)).to('cuda:0')
        if legacy:
            model_input = scaled
        else:
            # Historical R08 wrapper selects x, Q80 and R21 from the full slot layout.
            model_input = scaled.new_zeros((len(scaled), 2+len(OLD_QUALITIES), scaled.shape[-1]))
            model_input[:, [0, 1+OLD_QUALITIES.index(80), model_input.shape[1]-1]] = scaled
        values = net(model_input)[0].cpu().numpy()
        assert np.isfinite(values).all()
        result['score_'+token(OLD, seed)] = values
    return result


class Archives:
    def __init__(self):
        self.stack = ExitStack()
        self.opened = {}

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return self.stack.__exit__(*exception)

    def get(self, name):
        if name not in self.opened:
            self.opened[name] = self.stack.enter_context(zipfile.ZipFile(DATA/'test'/name))
        return self.opened[name]


def prepare_new(record, adapter, archives):
    try:
        native, upright, aligned = source_images(record, archives.get(record['archive']))
        images = [baseline_image(adapter.det, native, upright), aligned]
        # Transform each decoded recompression immediately to bound memory on large images.
        decoded = [adapter.tf(image) for image in images]
        decoded.extend(adapter.tf(compress(aligned, quality)[0]) for quality in QUALITIES)
        return decoded, None
    except (OSError, ValueError, Image.DecompressionBombError, zipfile.BadZipFile) as error:
        return None, repr(error)


@torch.inference_mode()
def new_shard(records, adapter, models, scaler, pool, archives):
    output = defaultdict(list)
    failures = []
    size = RUN['sample_batch']
    for start in range(0, len(records), size):
        part = records[start:start+size]
        prepared = list(pool.map(lambda row: prepare_new(row, adapter, archives), part))
        for row, (_, error) in zip(part, prepared):
            if error is not None:
                failures.append(dict(index=row['index'], id=row['id'], error=error))
        good = [(r, images) for r, (images, error) in zip(part, prepared) if error is None]
        if not good:
            continue
        scores, features = feature_batches(adapter, [image for _, views in good for image in views])
        width = 2+len(QUALITIES)
        scores = scores.reshape(len(good), width)
        features = features.reshape(len(good), width, -1)
        output['index'].append(np.array([row['index'] for row, _ in good], dtype='int64'))
        output['score_'+token(NATIVE, 0)].append(scores[:, 0])
        output['score_'+token(ALIGNED, 0)].append(scores[:, 1])
        for key, value in predict_new(features[:, 1:], scaler, models).items():
            output[key].append(value)
    return {key: np.concatenate(values) for key, values in output.items()}, failures


def verify_historical_old(detector, models):
    # Replay on pre-existing GenImage features without reusing their scores for AIGIBench.
    folder = R10/'features'/detector
    feature_file = np.load(folder/'features.npy', mmap_mode='r')
    good = np.flatnonzero(np.load(R10/'common_valid.npy'))[:16]
    assert len(good) == 16 and feature_file.shape[1] == 14
    inputs = feature_file[good][:, [0, 1+OLD_QUALITIES.index(80), 13]]
    predicted = predict_old(inputs, models)
    source = metadata(R10/'external'/detector/'conditions.json')
    for row in source:
        if row['method']=='R05_frozen_old_framework':
            expected = np.load(verified(R10/row['score_path'], row['score_sha256']), mmap_mode='r')[good]
            assert np.allclose(expected, predicted['score_'+token(OLD, row['seed'])], atol=5e-5, rtol=5e-5), row
    assert sum(row['method']=='R05_frozen_old_framework' for row in source) == len(SEEDS)


def verify_historical_new(detector, adapter, models, scaler):
    import io
    from PIL import Image, ImageOps
    from data import aligned

    _, _, folder = paths(detector, 'a01')
    manifest, _, _ = paths(detector, 'a01')
    with manifest.open(encoding='utf8') as stream:
        first = [json.loads(next(stream)) for _ in range(2)]
    historical = R21/'evaluation'/detector/'a01'
    receipt = metadata(historical/'summary.json')
    with np.load(verified(historical/'scores_and_choices.npz', receipt['files']['scores_and_choices.npz'])) as expected:
        assert np.array_equal(expected['index'][:2], [r['index'] for r in first])
        images = []
        for row in first:
            rgb = aligned(row)
            with Image.open(io.BytesIO(Path(row['source_path']).read_bytes())) as im:
                native = baseline_image(detector, im.convert('RGB'), ImageOps.exif_transpose(im).convert('RGB'))
            images.extend([adapter.tf(native), adapter.tf(rgb)])
            images.extend(adapter.tf(compress(rgb, quality)[0]) for quality in QUALITIES)
        with torch.inference_mode():
            logits, features = feature_batches(adapter, images)
        logits = logits.reshape(2, -1)
        assert np.allclose(logits[:, 0], expected['score_native_full_0'][:2], atol=2e-3, rtol=2e-4)
        # Compare frozen add-on outputs with the archived feature precision used by R21 for fixed slots.
        features = features.reshape(2, 38, -1)
        old = np.load(folder/'features.npy', mmap_mode='r')[:2]
        fixed_slots = [0, *(slot+1 for slot in FIXED)]
        historical_slots = [0, *range(5, 13)]
        assert np.allclose(features[:, np.array(fixed_slots)+1], old[:, historical_slots], atol=2e-3, rtol=2e-4)
        features[:, np.array(fixed_slots)+1] = old[:, historical_slots]
        for key, values in predict_new(features[:, 1:], scaler, models).items():
            if key.startswith('q_'):
                assert np.array_equal(values, expected[key][:2]), (detector, key)
            else:
                assert np.allclose(values, expected[key][:2], atol=2e-3, rtol=2e-4), (detector, key)


def shards(records, out, worker, workers, evaluate):
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    done, failed, total = 0, 0, 0
    width = RUN['shard_rows']
    for number, offset in enumerate(range(0, len(records), width)):
        if number % workers != worker:
            continue
        part = records[offset:offset+width]
        total += len(part)
        path = out/f'shard_{number:05d}.npz'
        receipt_path = path.with_suffix('.json')
        if receipt_path.is_file():
            receipt = metadata(receipt_path)
            assert receipt['manifest_sha256'] == metadata(ROOT/'sample_lock.json')['manifest_sha256']
            assert receipt['start']==offset and receipt['end']==offset+len(part)
            verified(path, receipt['sha256'])
        else:
            data, failures = evaluate(part)
            if 'index' not in data:
                data['index'] = np.empty(0, dtype='int64')
            failed_indices = {row['index'] for row in failures}
            assert list(data['index']) == [r['index'] for r in part if r['index'] not in failed_indices]
            save_npz(path, data)
            receipt = dict(start=offset, end=offset+len(part), failures=failures, sha256=sha(path),
                           manifest_sha256=metadata(ROOT/'sample_lock.json')['manifest_sha256'])
            dump(receipt_path, receipt)
        done += len(part)
        failed += len(receipt['failures'])
        progress = dict(worker=worker, processed=done, of_all=len(records), failures=failed,
                        through=offset+len(part), seconds=time.monotonic()-started)
        dump(out/f'progress_{worker}.json', progress)
        print('SCORED', out.name, progress, flush=True)
    return dict(status='COMPLETE', rows=total, failures=failed, seconds=time.monotonic()-started)


def load_records():
    sample = metadata(ROOT/'sample_lock.json')
    assert sample['audit_code_sha256'] == sha(ROOT/'scripts/audit.py')
    result = list(rows(verified(ROOT/'data_manifest.jsonl', sample['manifest_sha256'])))
    assert len(result)==sample['rows'] and all(r['index']==i for i,r in enumerate(result))
    return result


def new_worker(detector, smoke=False, historical_only=False):
    adapter, models, scaler = adapter_for(detector), new_models(detector), scaler_for(detector)
    verify_historical_new(detector, adapter, models, scaler)
    print('R21_REPLAY_OK', detector, flush=True)
    if historical_only:
        return
    records = load_records()
    with Archives() as archives, ThreadPoolExecutor(RUN['sample_batch']) as pool:
        def evaluate(part):
            for name in {r['archive'] for r in part}:
                archives.get(name)
            return new_shard(part, adapter, models, scaler, pool, archives)

        if smoke:
            probe = [next(r for r in records if r['generator']==group and r['label']==label)
                     for group in ['ProGAN', 'SocialRF'] for label in [0, 1]]
            data, failures = evaluate(probe)
            assert not failures and len(data['index'])==len(probe), failures
            adapter.assert_unchanged()
            dump(ROOT/'smoke'/f'{detector}.json', dict(status='PASSED', images=len(probe), historical_replay=True))
            return
        out = ROOT/'evaluation'/detector
        result = shards(records, out, 0, 1, evaluate)
        adapter.assert_unchanged()
        dump(out/'summary.json', dict(result, detector=detector, frozen_detector_unchanged=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('new', 'old', 'freeze'))
    parser.add_argument('item', nargs='?')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--historical-only', action='store_true')
    args = parser.parse_args()
    check_run()
    r21_lock()
    configure_torch()
    if args.kind == 'freeze':
        new, old = catalogs()
        dump(ROOT/'model_lock.json', dict(status='FROZEN', R21=new, R05=old))
    elif args.kind == 'new':
        new_worker(args.item, args.smoke, args.historical_only)
    else:
        from old_framework import old_worker
        old_worker(int(args.item), args.workers, args.smoke, args.historical_only)


if __name__ == '__main__':
    # Keep the module identity for the R05 worker, which reuses scoring helpers.
    sys.modules['score'] = sys.modules[__name__]
    main()
