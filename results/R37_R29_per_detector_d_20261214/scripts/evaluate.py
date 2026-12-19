from argparse import ArgumentParser
import time

from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from shared import ADAPTIVE, DA, METHOD, R21, Forwarder, dataset_inputs, original_logits, sigmoid
from crossing import bracket_search, qualities
from data import configure_torch, scaler_for, transform
from prepare import lock_for
from selection import AdaptiveConv, gather

import numpy as np
import torch


def models_for(detector):
    freeze = metadata(ROOT/'development_freeze.json')
    assert freeze['status'] == 'FROZEN' and freeze['trained_tasks'] == len(CFG['detectors'])*len(CFG['seeds'])
    pilot, signature = lock_for(detector)
    models = {}
    for row in metadata(verified(ROOT/'model_catalog.json', freeze['catalog_sha256'])):
        if row['detector'] != detector:
            continue
        weights = verified(ROOT/row['task']/'best_bacc.pt', row['files']['best_bacc.pt'])
        saved = torch.load(weights, map_location='cpu', weights_only=True)
        assert saved['selection_sha256'] == row['selection_sha256'] == signature
        assert saved['threshold'] == row['crossing_d'] == pilot['d'] and saved['epoch'] == row['selected_epoch']
        model = AdaptiveConv(CFG['detectors'][detector], 'fixed')
        model.load_state_dict(saved['model'])
        models[row['seed']] = model.to('cuda:0').eval()
    assert set(models) == set(CFG['seeds'])
    return models, pilot


class Search:
    def __init__(self, engine, images, original):
        self.engine = engine
        self.images = images
        self.original = sigmoid(original)
        self.features = {}
        self.probes = np.zeros(len(images), dtype='uint8')
        self.forwards = np.zeros(len(images), dtype='uint8')

    def request(self, keys):
        missing = [key for key in dict.fromkeys(keys) if key not in self.features]
        if missing:
            logits, features = self.engine.forward((self.images[i], q) for i, q in missing)
            for (i, q), score, feature in zip(missing, sigmoid(logits), features):
                self.features[i, q] = score, feature
                self.forwards[i] += 1

    def differences(self, rows, q):
        keys = list(zip(rows, q))
        self.probes[rows] += 1
        self.request(keys)
        return np.abs(np.array([self.features[key][0] for key in keys])-self.original[rows])

    def selected(self, chosen):
        keys = [(i, q) for i, row in enumerate(chosen) for q in row]
        self.request(keys)
        return np.stack([self.features[key][1] for key in keys]).reshape(len(chosen), chosen.shape[1], -1)


@torch.inference_mode()
def score(models, scaler, original, vectors, chosen):
    block = transform(scaler, np.concatenate((original[:, None], vectors), axis=1))
    features = torch.from_numpy(block).to('cuda:0')
    positions = torch.as_tensor(75-chosen.astype('int64'), device='cuda:0')
    return {seed:model.classify(features[:, 0], features[:, 1:], positions)[0].cpu().numpy()
            for seed, model in models.items()}


def adaptive_score(search, models, scaler, original, pilot):
    start = bracket_search(len(search.images), search.differences, pilot['d'], CFG['search_anchors'])
    choices = qualities(np.where(start > 0, start, pilot['initial_quality']))
    return start, choices, score(models, scaler, original, search.selected(choices), choices)


def score_batch(batch, engine, historical, original_logits, models, scaler, pilot):
    ids = np.array([index for index, _, _ in batch])
    images = [image for _, image, _ in batch]
    original = historical[ids, 0]
    search = Search(engine, images, original_logits[ids])
    tick = time.monotonic()
    found, chosen, adaptive_scores = adaptive_score(search, models, scaler, original, pilot)
    adaptive_seconds = time.monotonic()-tick
    adaptive_forwards = search.forwards.copy()
    fixed = np.broadcast_to(np.array(pilot['qualities'], dtype='uint8'), chosen.shape)
    fixed_scores = score(models, scaler, original, search.selected(fixed), fixed)
    payload = dict(index=ids, start=found.astype('uint8'), q=chosen, probes=search.probes,
                   adaptive_forwards=adaptive_forwards, combined_forwards=search.forwards)
    for method, values in ((METHOD, fixed_scores), (ADAPTIVE, adaptive_scores)):
        payload.update({f'score_{method}_{seed}':array for seed, array in values.items()})
    return payload, adaptive_seconds


def benchmark(detector, engine, scaler, models, pilot, output):
    result = output/'development_speed.json'
    if result.is_file():
        return
    records, _, _, folder, _ = dataset_inputs(detector, DA)
    archive = ROOT/'pilot'/detector/'curves.npz'
    with np.load(verified(archive, pilot['curves_sha256'])) as data:
        ids = data['index'][~data['fit']]
    reference = {}
    catalog = metadata(R21/'development_freeze.json')
    for row in metadata(verified(R21/'model_catalog.json', catalog['catalog_sha256'])):
        if row['detector'] == detector and row['variant'] == 'feature_first':
            path = verified(R21/row['task']/'best_bacc.pt', row['files']['best_bacc.pt'])
            old = AdaptiveConv(CFG['detectors'][detector], 'feature_first').to('cuda:0').eval()
            old.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
            reference[row['seed']] = old
    assert set(reference) == set(models)
    elapsed = {key:0. for key in ('R21_feature_first', ADAPTIVE)}
    forwards = dict.fromkeys(elapsed, 0)
    for begin in range(0, len(ids), CFG['online_batch']):
        batch = engine.load(records, ids[begin:begin+CFG['online_batch']])
        assert all(error is None for _, _, error in batch)
        images = [image for _, image, _ in batch]
        for mode in (list(elapsed) if (begin//CFG['online_batch']) % 2 == 0 else list(reversed(elapsed))):
            tick = time.monotonic()
            raw, original = engine.forward((image, 0) for image in images)
            search = Search(engine, images, raw)
            if mode == ADAPTIVE:
                adaptive_score(search, models, scaler, original, pilot)
            else:
                all_q = np.broadcast_to(np.arange(75, 39, -1), (len(images), 36))
                all_views = search.selected(all_q)
                block = np.concatenate((original[:, None], all_views), axis=1)
                features = torch.from_numpy(transform(scaler, block)).to('cuda:0')
                with torch.inference_mode():
                    for model in reference.values():
                        picks, _ = model.select(features[:, 0], candidates=features[:, 1:])
                        model.classify(features[:, 0], gather(features[:, 1:], picks), picks)[0].cpu()
            elapsed[mode] += time.monotonic()-tick
            forwards[mode] += len(images)+int(search.forwards.sum())
    dump(result, dict(images=len(ids), detector=detector, seconds=elapsed, forwards_including_original=forwards,
                      parallel_images=CFG['online_batch'], scope='DDA pilot audit', image_read_timing_included=False))


def evaluate(detector, dataset):
    started = time.monotonic()
    records, valid, historical, folder, receipt = dataset_inputs(detector, dataset)
    ids = np.flatnonzero(valid)
    verified(folder/'features.npy', receipt['features_sha256'])
    logits = original_logits(folder, len(records))
    models, pilot = models_for(detector)
    engine, scaler = Forwarder(detector, folder), scaler_for(detector)
    output = ROOT/'evaluation'/detector/dataset
    output.mkdir(parents=True, exist_ok=True)
    benchmark(detector, engine, scaler, models, pilot, output)
    width = CFG['shard_rows']
    parts, exclusions, adaptive_seconds, combined_seconds = [], [], 0., 0.
    for begin in range(0, len(ids), width):
        name = output/f'shard_{begin//width:05d}.npz'
        marker = name.with_suffix('.json')
        stop = min(len(ids), begin+width)
        if marker.exists():
            shard = metadata(marker)
            verified(name, shard['sha256'])
        else:
            tick = time.monotonic()
            blocks, failures, elapsed = [], [], 0.
            for offset in range(begin, stop, CFG['online_batch']):
                batch = engine.load(records, ids[offset:min(offset+CFG['online_batch'], stop)])
                failures.extend(error for _, _, error in batch if error is not None)
                ready = [row for row in batch if row[2] is None]
                if ready:
                    block, seconds = score_batch(ready, engine, historical, logits, models, scaler, pilot)
                    assert all(np.isfinite(values).all() for values in block.values())
                    blocks.append(block)
                    elapsed += seconds
            payload = {key:np.concatenate([entry[key] for entry in blocks]) for key in blocks[0]} if blocks else {}
            np.savez_compressed(name, **payload)
            shard = dict(sha256=sha(name), exclusions=failures, adaptive_seconds=elapsed,
                         combined_seconds=time.monotonic()-tick)
            dump(marker, shard)
        with np.load(name) as saved:
            if saved.files:
                parts.append(dict(saved))
        exclusions.extend(shard['exclusions'])
        adaptive_seconds += shard['adaptive_seconds']
        combined_seconds += shard['combined_seconds']
        dump(output/'progress.json', dict(done=stop, total=len(ids), failures=len(exclusions),
             adaptive_seconds=adaptive_seconds, combined_seconds=combined_seconds))
    engine.close()
    values = {key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    eligible = np.setdiff1d(ids, [row['index'] for row in exclusions])
    assert np.array_equal(eligible, values['index'])
    labels = np.array([records[index]['label'] for index in eligible])
    name = 'scores_and_choices.npz'
    np.savez_compressed(output/name, label=labels, **values)
    dump(output/'summary.json', dict(status='COMPLETE', detector=detector, dataset=dataset,
         scope_counts=dict(source=len(records), locked=len(ids), common=len(eligible)),
         manifest_sha256=receipt['manifest_sha256'], exclusions=exclusions,
         d=pilot['d'], fixed_qualities=pilot['qualities'], search_fallbacks=int((values['start'] == 0).sum()),
         mean_probes=float(values['probes'].mean()), probe_count_quantiles=np.quantile(values['probes'], [0,.5,.9,1]).tolist(),
         mean_adaptive_jpeg_forwards=float(values['adaptive_forwards'].mean()),
         combined_jpeg_forwards=int(values['combined_forwards'].sum()), adaptive_seconds=adaptive_seconds,
         combined_seconds=combined_seconds, seconds_this_run=time.monotonic()-started,
         quality_histogram=np.bincount(values['q'].ravel(), minlength=100).tolist(),
         files={key:sha(output/key) for key in (name, 'development_speed.json')}))


if __name__ == '__main__':
    lock()
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('detector', choices=list(CFG['detectors']))
    parser.add_argument('dataset', choices=list(CFG['datasets']))
    args = parser.parse_args()
    evaluate(args.detector, args.dataset)
