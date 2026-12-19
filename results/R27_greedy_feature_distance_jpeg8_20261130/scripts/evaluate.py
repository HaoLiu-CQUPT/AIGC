from argparse import ArgumentParser
import resource
import time

from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from shared import (
    METHOD, OLD_SLOTS, NOVEL, QUALITIES, AdaptiveConv, configure_torch, dataset_inputs,
    gather, pack_candidates, quality_summary, rms_distances, scaler_for, selected, token,
)
from data import aligned, collate, compress, forward_selected, frozen_adapter

import numpy as np
import torch
from torch.utils.data import DataLoader


class NewViews:
    def __init__(self, records, indices, preprocessing):
        self.records = records
        self.indices = indices
        self.preprocessing = preprocessing

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, offset):
        index = int(self.indices[offset])
        try:
            image = aligned(self.records[index])
            # Transfer one shared tensor storage per image across the worker boundary.
            views = torch.stack([self.preprocessing(compress(image, QUALITIES[slot])[0]) for slot in NOVEL])
            return index, views, None
        except (OSError, ValueError, AssertionError) as exc:
            return index, [], f'{type(exc).__name__}: {exc}'


def models_for(detector):
    freeze = metadata(ROOT/'development_freeze.json')
    assert freeze['status'] == 'FROZEN' and freeze['trained_tasks'] == len(CFG['detectors'])*len(CFG['seeds'])
    info = ROOT/'selections'/detector/'summary.json'
    threshold = metadata(info)['threshold']
    models = {}
    for row in metadata(verified(ROOT/'model_catalog.json', freeze['catalog_sha256'])):
        if row['detector'] != detector:
            continue
        path = verified(ROOT/row['task']/'best_bacc.pt', row['files']['best_bacc.pt'])
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['selection_sha256'] == sha(info) == row['selection_sha256']
        assert saved['threshold'] == threshold == row['threshold'] and saved['epoch'] == row['selected_epoch']
        net = AdaptiveConv(CFG['detectors'][detector], 'fixed')
        net.load_state_dict(saved['model'])
        models[METHOD, row['seed']] = net.to('cuda:0').eval()
    assert len(models) == len(CFG['seeds'])
    return models, threshold


@torch.inference_mode()
def score_batch(batch, historical, detector, adapter, scaler, models, threshold):
    index = np.array([row[0] for row in batch], dtype='int64')
    jobs = [(i, slot, value) for i, values, _ in batch for slot, value in zip(NOVEL, values)]
    fresh = forward_selected(detector, adapter, jobs)
    novel = np.stack([np.stack([fresh[i, slot] for slot in NOVEL]) for i in index])
    block = pack_candidates(historical[np.ix_(index, OLD_SLOTS)], novel, scaler)
    candidates = block[:, 1:].contiguous()
    picks, mode, applied, steps = selected(rms_distances(candidates), threshold)
    pick_tensor = torch.from_numpy(picks.astype('int64')).to('cuda:0')
    values = gather(candidates, pick_tensor)
    scores = {f'score_{token(key)}':model.classify(block[:, 0], values, pick_tensor)[0].cpu().numpy()
              for key, model in models.items()}
    assert all(np.isfinite(value).all() for value in scores.values())
    return dict(index=index, picks=picks, mode=mode, threshold=applied, step_distance=steps, **scores)


def evaluate(detector, dataset):
    started = time.monotonic()
    records, valid, old, folder, receipt = dataset_inputs(detector, dataset)
    historical_ids = np.flatnonzero(valid)
    assert metadata(folder/'completion.json')['features_sha256'] == receipt['features_sha256']
    models, threshold = models_for(detector)
    adapter, scaler = frozen_adapter(detector, folder), scaler_for(detector)
    output = ROOT/'evaluation'/detector/dataset
    output.mkdir(parents=True, exist_ok=True)
    width = CFG['shard_rows']
    keys = ['index', 'picks', 'mode', 'threshold', 'step_distance', *(f'score_{token(key)}' for key in models)]
    collected = {key:[] for key in keys}
    exclusions = []

    def files(offset):
        return output/f'shard_{offset//width:05d}.npz', output/f'shard_{offset//width:05d}.json'

    def consume(offset):
        archive, marker = files(offset)
        done = metadata(marker)
        with np.load(verified(archive, done['sha256'])) as data:
            assert set(data.files) == set(keys)
            for key in keys:
                collected[key].append(data[key])
        exclusions.extend(done['exclusions'])
        return done['attempted']

    offset = 0
    while offset < len(historical_ids) and files(offset)[1].exists():
        offset += consume(offset)
    remaining = NewViews(records, historical_ids[offset:], adapter.tf)
    batches = DataLoader(remaining, batch_size=8, num_workers=CFG['quality_workers'], collate_fn=collate)
    pending, failed, attempted = [], [], 0
    for batch in batches:
        attempted += len(batch)
        ready = [row for row in batch if row[2] is None]
        failed.extend(dict(index=index, id=records[index]['id'], error=error)
                      for index, _, error in batch if error is not None)
        if ready:
            pending.append(score_batch(ready, old, detector, adapter, scaler, models, threshold))
        if attempted == width or offset+attempted == len(historical_ids):
            archive, marker = files(offset)
            empty = dict(index=np.empty(0, dtype='int64'), picks=np.empty((0, 8), dtype='uint8'),
                         mode=np.empty(0, dtype='uint8'), threshold=np.empty(0, dtype='float32'),
                         step_distance=np.empty((0, 7), dtype='float32'))
            payload = {key:np.concatenate([block[key] for block in pending]) if pending else
                       empty.get(key, np.empty(0, dtype='float32')) for key in keys}
            np.savez_compressed(archive, **payload)
            dump(marker, dict(sha256=sha(archive), attempted=attempted, exclusions=failed))
            offset += consume(offset)
            pending, failed, attempted = [], [], 0
            info = dict(detector=detector, dataset=dataset, done=offset, total=len(historical_ids),
                        failures=len(exclusions), new_forwards=28*(offset-len(exclusions)), seconds=time.monotonic()-started)
            dump(output/'progress.json', info)
            print('EXTERNAL', info, flush=True)
    adapter.assert_unchanged()
    payload = {key:np.concatenate(blocks) for key, blocks in collected.items()}
    expected = np.setdiff1d(historical_ids, [row['index'] for row in exclusions])
    assert np.array_equal(payload['index'], expected) and len(expected)
    labels = [records[index]['label'] for index in expected]
    name = 'scores_and_choices.npz'
    np.savez_compressed(output/name, label=labels, **payload)
    dump(output/'summary.json', dict(status='COMPLETE', detector=detector, dataset=dataset, models=len(models),
         scope_counts=dict(source=len(records), locked=len(historical_ids), common=len(expected)),
         manifest_sha256=receipt['manifest_sha256'], exclusions=exclusions, threshold=threshold,
         new_forwards=28*len(expected), seconds=time.monotonic()-started,
         selection=quality_summary(payload['picks'], payload['mode'], payload['threshold'], payload['step_distance']),
         files={name:sha(output/name)}))


if __name__ == '__main__':
    lock()
    configure_torch()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < 16384:
        limit = 16384 if hard == resource.RLIM_INFINITY else min(16384, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    parser = ArgumentParser()
    parser.add_argument('detector', choices=list(CFG['detectors']))
    parser.add_argument('dataset', choices=list(CFG['datasets']))
    args = parser.parse_args()
    evaluate(args.detector, args.dataset)
