import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parent/'R25_AIGIBench_R21_frozen_20261129'/'scripts'))
from audit import image_pair, metadata, pixel, rows, sha, dump
from score import (ALIGNED, CFG, NATIVE, OLD, OLD_QUALITIES, R21, SEEDS, VARIANTS, adapter_for, catalogs,
                   compress, configure_torch, feature_batches, legacy_models, new_models,
                   predict_new, predict_old, save_npz, scaler_for, token, verified, verify_historical_old)
from data import JPEG
from selection import FIXED, NOVEL, QUALITIES

import numpy as np
from PIL import Image, features, __version__ as pillow_version
import torch

RUN = metadata(ROOT/'config.json')
SCOPE = RUN['scope']
SYNTH = ROOT.parent/RUN['synthbuster']
CHAM = ROOT.parent/RUN['chameleon']


def verify_code():
    for folder in (ROOT, R21, ROOT.parent/RUN['reference_tools']):
        for name, digest in metadata(folder/'code_lock.json')['files'].items():
            verified(folder/name, digest)
    assert SEEDS == RUN['seeds'] and set(CFG['detectors']) == set(RUN['detectors'])
    assert VARIANTS == tuple(RUN['variants'])


def sample(dataset):
    folder = SYNTH if dataset=='synthbuster' else CHAM
    source = metadata(folder/'sample_lock.json')
    if dataset=='synthbuster':
        prior = ROOT.parent/RUN['synthbuster_scope']
        lock = metadata(prior/'sample_lock.json')
        assert source['manifest_sha256']==lock['source_manifest_sha256']
        digest = source['manifest_sha256']
        base = np.load(verified(folder/'common_valid.npy',metadata(folder/'common_valid_summary.json')['sha256']))
        source_scope = np.load(verified(folder/'scope_masks'/f'{SCOPE}.npy',source['scope_masks'][SCOPE]['sha256']))
    else:
        prior = folder
        lock = source
        audit = metadata(folder/'audit_lock.json')
        digest = audit['manifest_sha256']
        assert digest==lock['manifest_sha256'] and not audit['generator_metadata']
        assert audit['candidates']['all']-audit['eligible']['all']==16
    records = list(rows(verified(folder/'data_manifest.jsonl',digest)))
    mask = np.load(verified(prior/'scope_masks'/f'{SCOPE}.npy',lock['scopes'][SCOPE]['sha256']))
    assert len(mask)==len(records) and mask.dtype==np.bool_
    if dataset=='synthbuster':
        assert np.array_equal(mask,base & source_scope)
    ids = np.flatnonzero(mask)
    label = np.asarray([records[index]['label'] for index in ids])
    assert np.bincount(label,minlength=2).tolist()==([1000,9000] if dataset=='synthbuster' else [14863,11154])
    assert len({row['id'] for row in records})==len(records)
    return records, ids, digest


def legacy_scores(detector, dataset, ids, count):
    prior = SYNTH if dataset=='synthbuster' else CHAM
    folder = prior/'evaluation'/detector
    receipt = metadata(folder/'summary.json')
    assert receipt['status']=='COMPLETE' and receipt['scopes'][SCOPE]==len(ids)
    with np.load(verified(folder/'scores.npz',receipt['files']['scores.npz'])) as values:
        if dataset=='chameleon':
            assert np.array_equal(ids,values['indices'])
            return {key:values[key] for key in ('native_full_seed0','native_aligned_seed0')}
        result = {key:values[key][ids] for key in ('native_full_seed0','native_aligned_seed0',
                  *(f'{OLD}_seed{seed}' for seed in SEEDS))}
        assert values['native_full_seed0'].shape==(count,)
        return result


def images(record):
    raw = Path(record['source_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=record['file_sha256']:
        raise ValueError('image hash differs from locked manifest')
    native, upright = image_pair(raw)
    left, top = record['crop_left'], record['crop_top']
    aligned = upright.crop((left,top,left+record['aligned_width'],top+record['aligned_height']))
    if pixel(aligned)!=record['aligned_pixel_sha256']:
        raise ValueError('aligned RGB digest differs from locked manifest')
    return native, upright, aligned


def validate_contract(folder, digest, adapter, expected_qualities):
    contract = metadata(verified(folder/'contract.json',digest))
    assert contract['jpeg']==JPEG and contract['qualities']==expected_qualities
    assert contract['Pillow']==pillow_version and contract['libjpeg']==features.version('jpg')
    for key in ('detector','dimension','checkpoint_sha256','transform','TF32'):
        assert contract[key]==adapter.contract[key], (folder,key)


def fixed_cache(dataset, detector, adapter, count, manifest):
    if dataset=='synthbuster':
        folder = SYNTH/'features'/detector
        receipt = metadata(folder/'completion.json')
        assert receipt['status']=='COMPLETE' and receipt['N']==count and receipt['model_unchanged']
        validate_contract(folder,receipt['contract_sha256'],adapter,OLD_QUALITIES)
        values = np.load(verified(folder/'features.npy',receipt['features_sha256']),mmap_mode='r')
        assert values.shape==(count,14,CFG['detectors'][detector])
        return values[:,[0,*range(5,13)]]
    stride = metadata(CHAM/'config.json')['shard_size']
    result = np.empty((count,9,CFG['detectors'][detector]),dtype='float32')
    for part, offset in enumerate(range(0,count,stride)):
        folder = CHAM/'features'/detector/f'part_{part:04d}'
        receipt = metadata(folder/'completion.json')
        end = min(offset+stride,count)
        assert receipt['status']=='COMPLETE' and receipt['detector_unchanged'] and receipt['manifest_sha256']==manifest
        assert (receipt['start'],receipt['end'])==(offset,end)
        validate_contract(folder,receipt['files']['contract.json'],adapter,[75-slot for slot in FIXED])
        block = np.load(verified(folder/'features.npy',receipt['files']['features.npy']),mmap_mode='r')
        assert block.shape==(end-offset,17,result.shape[-1])
        result[offset:end] = block[:,:9]
    return result


@torch.inference_mode()
def extract(adapter, views):
    grouped = defaultdict(list)
    for index, view in enumerate(views):
        grouped[tuple(view.shape)].append(index)
    logits = np.empty(len(views),dtype='float32')
    vectors = np.empty((len(views),CFG['detectors'][adapter.det]),dtype='float32')
    for indices in grouped.values():
        values, features = feature_batches(adapter,[views[index] for index in indices])
        logits[indices], vectors[indices] = values, features
    return logits, vectors


def replay(detector, adapter, records, ids, cached, references):
    positions = np.linspace(0,len(ids)-1,5,dtype=int)
    errors = []
    for position in positions:
        index = ids[position]
        native, upright, aligned = images(records[index])
        views = [native if detector!='dda' else upright, aligned]
        views.extend(compress(aligned,QUALITIES[slot])[0] for slot in FIXED)
        logits, vectors = extract(adapter,[adapter.tf(view) for view in views])
        expected = np.array([references['native_full_seed0'][position],references['native_aligned_seed0'][position]])
        np.testing.assert_allclose(logits[:2],expected,atol=2e-3,rtol=2e-4)
        np.testing.assert_allclose(vectors[1:],cached[index],atol=2e-3,rtol=2e-4)
        errors.append((float(np.max(np.abs(logits[:2]-expected))),float(np.max(np.abs(vectors[1:]-cached[index])))))
    return dict(sample_indices=ids[positions].tolist(),max_score_error=max(row[0] for row in errors),
                max_feature_error=max(row[1] for row in errors))


def prepare(row, adapter):
    try:
        _, _, aligned = images(row)
        return [adapter.tf(compress(aligned,QUALITIES[slot])[0]) for slot in NOVEL], None
    except (OSError,ValueError,Image.DecompressionBombError) as error:
        return None, repr(error)


def new_block(part, records, cache, adapter, models, scaler, pool):
    output = defaultdict(list)
    failures = []
    size = RUN['sample_batch']
    for offset in range(0,len(part),size):
        ids = part[offset:offset+size]
        ready = []
        for index, (views,error) in zip(ids,pool.map(lambda row: prepare(row,adapter),(records[i] for i in ids))):
            if error is not None:
                failures.append(dict(index=int(index),id=records[index]['id'],error=error))
            else:
                ready.append((index,views))
        if not ready:
            continue
        indices = [index for index,_ in ready]
        _, vectors = extract(adapter,[view for _,views in ready for view in views])
        data = np.empty((len(ready),37,cache.shape[-1]),dtype='float32')
        data[:,[0,*(slot+1 for slot in FIXED)]] = cache[indices]
        data[:,[slot+1 for slot in NOVEL]] = vectors.reshape(len(ready),len(NOVEL),-1)
        output['index'].append(np.array(indices,dtype='int64'))
        for key, value in predict_new(data,scaler,models).items():
            output[key].append(value)
    return {key:np.concatenate(values) for key,values in output.items()}, failures


def run_shards(folder, ids, manifest, evaluate, worker=0, workers=1):
    folder.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    step = RUN['shard_rows']
    numbers = list(range(worker,(len(ids)+step-1)//step,workers))
    done = failures = 0
    total = sum(len(ids[number*step:(number+1)*step]) for number in numbers)
    for number in numbers:
        part = ids[number*step:(number+1)*step]
        path = folder/f'shard_{number:05d}.npz'
        receipt_path = path.with_suffix('.json')
        if receipt_path.is_file():
            receipt = metadata(receipt_path)
            assert receipt['indices']==part.tolist() and receipt['manifest_sha256']==manifest
            verified(path,receipt['sha256'])
        else:
            values, excluded = evaluate(part)
            index = values.setdefault('index',np.empty(0,dtype='int64'))
            assert np.array_equal(index,np.setdiff1d(part,[row['index'] for row in excluded]))
            save_npz(path,values)
            receipt = dict(indices=part.tolist(),manifest_sha256=manifest,sha256=sha(path),failures=excluded)
            dump(receipt_path,receipt)
        done += len(part)
        failures += len(receipt['failures'])
        if done==total or number%8==worker%8:
            progress = dict(processed=done,total=total,failures=failures,seconds=time.monotonic()-started)
            dump(folder/f'progress_{worker}.json',progress)
            print(folder,progress,flush=True)
    return dict(rows=done,failures=failures,shards=len(numbers),seconds=time.monotonic()-started)


def run_new(detector, dataset):
    adapter, models, scaler = adapter_for(detector), new_models(detector), scaler_for(detector)
    with ThreadPoolExecutor(RUN['sample_batch']) as pool:
        records, ids, manifest = sample(dataset)
        folder = ROOT/'evaluation'/dataset/detector
        references = legacy_scores(detector,dataset,ids,len(records))
        cached = fixed_cache(dataset,detector,adapter,len(records),manifest)
        checks = replay(detector,adapter,records,ids,cached,references)
        print('REPLAY_PASSED',detector,dataset,checks,flush=True)
        result = run_shards(folder,ids,manifest,lambda part: new_block(part,records,cached,adapter,models,scaler,pool))
        adapter.assert_unchanged()
        dump(folder/'summary.json',dict(status='COMPLETE',manifest_sha256=manifest,replay=checks,**result))


@torch.inference_mode()
def old_block(part, records, vae, adapters, models, counters):
    from old_framework import reconstruct
    from vae_memory import install_oom_fallback
    output = defaultdict(list)
    failures = []
    for offset in range(0,len(part),4):
        ready = []
        for index in part[offset:offset+4]:
            row = records[index]
            try:
                _,_,aligned = images(row)
                quality, _ = compress(aligned,80)
                seed = int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)
                original = torch.nn.Conv2d.forward
                try:
                    torch.nn.Conv2d.forward = install_oom_fallback(counters)
                    restored = reconstruct(aligned,vae,seed)
                finally:
                    torch.nn.Conv2d.forward = original
                ready.append((index,(aligned,quality,restored)))
            except (OSError,ValueError,torch.cuda.OutOfMemoryError,Image.DecompressionBombError) as error:
                failures.append(dict(index=int(index),id=row['id'],error=repr(error)))
                if isinstance(error,torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
        if not ready:
            continue
        output['index'].append(np.array([index for index,_ in ready],dtype='int64'))
        for detector, adapter in adapters.items():
            _, vectors = extract(adapter,[adapter.tf(view) for _,triplet in ready for view in triplet])
            for key,value in predict_old(vectors.reshape(len(ready),3,-1),models[detector]).items():
                output[f'{detector}_{key}'].append(value)
    return {key:np.concatenate(values) for key,values in output.items()}, failures


def run_old(worker):
    from old_framework import isolated_adapter, vae_for
    records, ids, manifest = sample('chameleon')
    adapters = {detector:isolated_adapter(detector) for detector in RUN['detectors']}
    models = {detector:legacy_models(detector) for detector in adapters}
    for detector in adapters:
        verify_historical_old(detector,models[detector])
    vae = vae_for()
    counters = defaultdict(int)
    folder = ROOT/'evaluation'/'chameleon'/'R05'
    smoke = [next(index for index in ids if records[index]['label']==label) for label in (0,1)]
    trial, fail = old_block(smoke,records,vae,adapters,models,counters)
    assert not fail and np.array_equal(trial['index'],smoke)
    print('R05_REPLAY_AND_CHAMELEON_SMOKE_PASSED',flush=True)
    result = run_shards(folder,ids,manifest,lambda part: old_block(part,records,vae,adapters,models,counters),
                        worker,RUN['old_workers'])
    for adapter in adapters.values():
        adapter.assert_unchanged()
    assert all(not parameter.requires_grad for parameter in vae.parameters())
    dump(folder/f'summary_{worker}.json',dict(status='COMPLETE',manifest_sha256=manifest,**result,**counters))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('lock','new','old'))
    parser.add_argument('item',nargs='?')
    parser.add_argument('dataset',nargs='?',choices=('synthbuster','chameleon'))
    args = parser.parse_args()
    verify_code()
    configure_torch()
    if args.action=='lock':
        modern, older = catalogs()
        samples = {}
        for name in ('synthbuster','chameleon'):
            records,ids,digest = sample(name)
            for detector in RUN['detectors']:
                legacy_scores(detector,name,ids,len(records))
            samples[name] = dict(locked=len(ids),manifest_sha256=digest)
        dump(ROOT/'input_lock.json',dict(samples=samples,R21=modern,R05=older))
    elif args.action=='new':
        run_new(args.item,args.dataset)
    else:
        run_old(int(args.item))


if __name__=='__main__':
    main()
