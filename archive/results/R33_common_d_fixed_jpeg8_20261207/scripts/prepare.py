import hashlib
import json
from pathlib import Path
import time

from r07_common import CFG, ROOT, dump, metadata, sha, verified
from shared import DA, R21, Forwarder, dataset_inputs
from data import scaler_for, transform
from selection import NOVEL, QUALITIES

import numpy as np


def configurations(detector):
    return {tag: tuple(grid) for tag, grid in CFG['qualities_by_detector'][detector].items()}


def signature(detector, qualities):
    return hashlib.sha256(json.dumps([detector, list(qualities), CFG['candidate_receipt_sha256']]).encode()).hexdigest()


def prepare(detector, records, historical, folder, receipt):
    qualities = sorted({q for grid in configurations(detector).values() for q in grid}, reverse=True)
    selection_sha = signature(detector, qualities)
    path = ROOT/'development_cache'/detector
    path.mkdir(parents=True, exist_ok=True)
    archive = path/'standardized_features.npy'
    marker = path/'completion.json'
    if marker.is_file():
        result = metadata(marker)
        assert result['selection_sha256'] == selection_sha
        return np.load(verified(archive, result['vectors_sha256']), mmap_mode='r'), result

    started = time.monotonic()
    contract = metadata(verified(folder/'contract.json', metadata(folder/'completion.json')['contract_sha256']))
    verified(folder/'features.npy', receipt['features_sha256'])
    old = contract.get('branches') or ['x', *(f'J{q}' for q in contract['qualities'])]
    assert old[0] == 'x'
    old_slots = {q:old.index(f'J{q}') for q in qualities if f'J{q}' in old}
    novel_slots = {q:slot for slot, q in enumerate(QUALITIES[i] for i in NOVEL)
                   if q in qualities and q not in old_slots}
    novel = None
    if novel_slots:
        base = R21/'development_cache'/detector
        completion = metadata(base/'completion.json')
        assert completion['status'] == 'COMPLETE' and not completion['failures']
        assert completion['manifest_sha256'] == receipt['manifest_sha256']
        assert completion['old_features_hash'] == receipt['features_sha256']
        assert completion['novel_qualities'] == [QUALITIES[i] for i in NOVEL]
        novel = np.load(verified(base/'novel.npy', completion['feature_hash']), mmap_mode='r')
    prior = Path(CFG['r29'])/'development_cache'/detector
    prior_result = metadata(prior/'completion.json')
    prior_slots = {q:1+prior_result['qualities'].index(q) for q in qualities
                   if q in prior_result['qualities'] and q not in old_slots and q not in novel_slots}
    prior_vectors = None
    if prior_slots:
        assert prior_result['manifest_sha256'] == receipt['manifest_sha256']
        prior_vectors = np.load(verified(prior/'standardized_features.npy', prior_result['vectors_sha256']), mmap_mode='r')
    missing = [q for q in qualities if q not in old_slots and q not in novel_slots and q not in prior_slots]
    engine = Forwarder(detector, folder) if missing else None
    scaler = scaler_for(detector)
    work = archive.with_suffix('.partial.npy')
    shape = len(records), 1+len(qualities), CFG['detectors'][detector]
    stride = CFG['shard_rows']
    progress = path/'progress.json'
    done = 0
    if progress.exists():
        saved = metadata(progress)
        assert saved['selection_sha256'] == selection_sha
        done = saved['rows']
    if done == len(records) and archive.exists():
        work = archive
    assert not done or work.exists()
    target = np.lib.format.open_memmap(work, mode='r+' if work.exists() else 'w+', dtype='float32', shape=shape)
    assert target.shape == shape
    for begin in range(done, len(records), stride):
        end = min(begin+stride, len(records))
        data = np.zeros((end-begin, *shape[1:]), dtype='float32')
        data[:, 0] = historical[begin:end, 0]
        for column, q in enumerate(qualities, start=1):
            if q in old_slots:
                data[:, column] = historical[begin:end, old_slots[q]]
            elif q in novel_slots:
                data[:, column] = novel[begin:end, novel_slots[q]]
        if missing:
            for offset in range(begin, end, CFG['online_batch']):
                limit = min(offset+CFG['online_batch'], end)
                batch = engine.load(records, range(offset, limit))
                errors = [error for _, _, error in batch if error is not None]
                if errors:
                    dump(path/'failure.json', dict(errors=errors))
                    raise RuntimeError(f'DDA image replay failed for {detector}')
                _, vectors = engine.forward((image, q) for _, image, _ in batch for q in missing)
                columns = [1+qualities.index(q) for q in missing]
                data[offset-begin:limit-begin, columns] = vectors.reshape(len(batch), len(missing), shape[-1])
        data = transform(scaler, data)
        for q, column in prior_slots.items():
            data[:, 1+qualities.index(q)] = prior_vectors[begin:end, column]
        assert np.isfinite(data).all(), (detector, begin)
        target[begin:end] = data
        target.flush()
        dump(progress, dict(rows=end, total=len(records), new_forwards=end*len(missing), fresh_qualities=missing,
                            selection_sha256=selection_sha, seconds=time.monotonic()-started))
    if engine:
        engine.close()
    del target
    if work != archive:
        work.replace(archive)
    result = dict(status='COMPLETE', manifest_sha256=receipt['manifest_sha256'], selection_sha256=selection_sha,
                  qualities=qualities, original_cache_qualities=list(old_slots), r21_cache_qualities=list(novel_slots),
                  r29_cache_qualities=list(prior_slots),
                  fresh_qualities=missing, new_forwards=len(records)*len(missing),
                  seconds=time.monotonic()-started, vectors_sha256=sha(archive))
    dump(marker, result)
    return np.load(archive, mmap_mode='r'), result
