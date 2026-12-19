"""Score the frozen winner using only the eight qualities recorded by training."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import nullcontext
import time

import numpy as np
from PIL import Image
import torch

from r07_common import CFG, ROOT, dump, metadata, sha, verified
from external_sources import (ALIGNED, DATASETS, METHOD, comparison_inputs, external_lock,
                              frozen, r30_score, r31_inputs, score_key)
from data import configure_torch
from evaluate import score
from selection import AdaptiveConv


def models_for(detector):
    freeze = metadata(ROOT/'development_freeze.json')
    assert freeze['status'] == 'FROZEN'
    qualities = tuple(freeze['qualities'][detector])
    assert len(qualities) == len(set(qualities)) == 8
    catalog = metadata(verified(ROOT/'model_catalog.json', freeze['catalog_sha256']))
    models = {}
    for row in catalog[freeze['selected_candidate']][detector]:
        assert tuple(row['qualities']) == qualities
        saved = torch.load(verified(ROOT/row['task']/'best_bacc.pt', row['files']['best_bacc.pt']),
                           map_location='cpu', weights_only=True)
        assert tuple(saved['qualities']) == qualities and saved['selection_sha256'] == row['selection_sha256']
        assert saved['epoch'] == row['selected_epoch']
        model = AdaptiveConv(CFG['detectors'][detector], 'fixed')
        model.load_state_dict(saved['model'])
        models[row['seed']] = model.to('cuda:0').eval()
    assert set(models) == set(CFG['seeds'])
    return models, qualities


def verify_replay(raw, archived, live, dataset, detector, records, engine, archives, out, manifest):
    """Verify outliers in the original R25 batch, whose packing differs from R33."""
    atol, rtol = 2e-3, 2e-4
    mismatch = ~np.isclose(raw, archived, atol=atol, rtol=rtol)
    if not mismatch.any():
        return
    if dataset != 'aigibench':
        np.testing.assert_allclose(raw, archived, atol=atol, rtol=rtol)
    legacy = frozen.historical
    width, batch_size = legacy.RUN['shard_rows'], legacy.RUN['sample_batch']
    batches = {}
    for index, current, expected in zip(live[mismatch], raw[mismatch], archived[mismatch]):
        index = int(index)
        shard, within = divmod(index, width)
        begin = shard * width + within // batch_size * batch_size
        if begin not in batches:
            folder = legacy.ROOT/'evaluation'/detector
            mark = metadata(folder/f'shard_{shard:05d}.json')
            assert mark['manifest_sha256'] == manifest and mark['start'] == shard * width
            rows = records[begin:min(begin+batch_size, mark['end'])]
            packed = [legacy.prepare_new(row, engine.adapter, archives) for row in rows]
            historical_exclusions = {event['index'] for event in mark['failures']}
            assert {row['index'] for row, (_, err) in zip(rows, packed) if err} == (
                {row['index'] for row in rows} & historical_exclusions)
            good = [(row['index'], views) for row, (views, err) in zip(rows, packed) if err is None]
            with torch.inference_mode():
                logits, _ = legacy.feature_batches(engine.adapter, [view for _, views in good for view in views])
            batches[begin] = dict(zip((i for i, _ in good), logits[1::2+len(legacy.QUALITIES)]))
        replay = batches[begin][index]
        audit = dict(index=index, id=records[index]['id'], archived_aligned_logit=float(expected),
                     fixed_batch_logit=float(current), historical_batch_logit=float(replay),
                     historical_batch_start=begin, same_class_at_logit_zero=bool((expected>0)==(current>0)),
                     archived_replay_passed=bool(np.isclose(replay,expected,atol=atol,rtol=rtol)))
        dump(out/'replay_audit'/f'{index:07d}.json', audit)
        assert audit['archived_replay_passed'], audit


def evaluate(dataset, detector):
    started = time.monotonic()
    records, indices, refs, receipt, folder, vectors = comparison_inputs(dataset, detector)
    engine = frozen.Forwarder(detector, folder)
    scaler = frozen.scaler_for(detector)
    models, qualities = models_for(detector)
    feature_receipt = metadata(folder/'completion.json')
    contract = metadata(verified(folder/'contract.json', feature_receipt['contract_sha256']))
    cached = {}
    if vectors is not None:
        branches = contract.get('branches') or ['x', *(f'J{q}' for q in contract['qualities'])]
        assert branches[0] == 'x'
        if dataset == 'a01':
            verified(folder/'features.npy', receipt['features_sha256'])
        cached = {q:branches.index(f'J{q}') for q in qualities if f'J{q}' in branches}
    fresh = tuple(q for q in qualities if q not in cached)
    assert tuple(q for q in qualities if q in cached or q in fresh) == qualities
    out = ROOT/'evaluation'/dataset/detector
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out/'execution_plan.json'
    plan = dict(
        dataset=dataset, detector=detector, manifest_sha256=receipt['manifest_sha256'],
        development_freeze_sha256=sha(ROOT/'development_freeze.json'), qualities=list(qualities),
        cached_qualities=list(cached), fresh_qualities=list(fresh), original_features_cached=vectors is not None,
        per_image_quality_selection=False,
    )
    if plan_path.exists():
        assert metadata(plan_path) == plan
    else:
        dump(plan_path, plan)
    with (frozen.historical.Archives() if dataset == 'aigibench' else nullcontext(None)) as archives:
        if archives:
            for archive in sorted({records[i]['archive'] for i in indices}):
                archives.get(archive)

        def decode(index):
            record = records[index]
            try:
                if dataset in ('a01', 'genimage'):
                    return (index, frozen.aligned(record)), None
                if dataset in ('synthbuster', 'chameleon'):
                    return (index, r31_inputs.r26.images(record)[2]), None
                return (index, frozen.load_verified(record, archives)[2]), None
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                return None, dict(index=int(index), id=record['id'], error=repr(error))

        def run_batch(ids):
            chunks, failures = defaultdict(list), []
            batch_size = 24 if dataset == 'aigibench' else 32
            for start in range(0, len(ids), batch_size):
                decoded = list(engine.workers.map(decode, ids[start:start+batch_size]))
                failures.extend(error for _, error in decoded if error is not None)
                ready = [item for item, error in decoded if error is None]
                if not ready:
                    continue
                live, images = zip(*ready)
                live = np.asarray(live, dtype='int64')
                if vectors is None:
                    raw, original = engine.forward((image, 0) for image in images)
                    replay = refs[ALIGNED, 0][np.searchsorted(indices, live)]
                    verify_replay(raw, replay, live, dataset, detector, records, engine, archives, out,
                                  receipt['manifest_sha256'])
                else:
                    original = vectors[live, 0]
                if fresh:
                    _, new = engine.forward((image, q) for image in images for q in fresh)
                    new = new.reshape(len(live), len(fresh), CFG['detectors'][detector])
                ordered = np.stack([vectors[live, cached[q]] if q in cached else new[:, fresh.index(q)]
                                    for q in qualities], axis=1)
                exact = np.broadcast_to(np.asarray(qualities, dtype='uint8'), (len(live), 8))
                assert np.array_equal(exact[0], qualities)
                for seed, results in score(models, scaler, original, ordered, exact).items():
                    chunks[score_key(METHOD, seed)].append(results)
                chunks['index'].append(live)
                chunks['q'].append(exact)
            result = {key:np.concatenate(parts) for key,parts in chunks.items()}
            if not result:
                result = dict(index=np.empty(0, dtype='int64'), q=np.empty((0,8), dtype='uint8'),
                              **{score_key(METHOD, seed):np.empty(0, dtype='float32') for seed in models})
            return result, failures, 0.

        payload, stats = r30_score.run_shards(indices, out, run_batch)
    engine.close()
    assert np.all(payload['q'] == np.asarray(qualities))
    end = out/'scores.npz'
    r30_score.save_arrays(end, dict(label=[records[i]['label'] for i in payload['index']], **payload))
    replay = {path.name:sha(path) for path in sorted((out/'replay_audit').glob('*.json'))}
    dump(out/'summary.json', dict(stats, **plan, scores_sha256=sha(end),
                                  original_head_replay_audit=replay,
                                  seconds_with_setup=time.monotonic()-started))


if __name__ == '__main__':
    external_lock()
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('detector', choices=CFG['detectors'])
    args = parser.parse_args()
    evaluate(args.dataset, args.detector)
