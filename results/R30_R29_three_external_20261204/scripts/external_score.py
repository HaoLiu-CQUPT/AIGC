import argparse
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image
import torch

from run_common import CFG, ROOT, SEEDS, dump, lock, read, sha, verified
from frozen import (ADAPTIVE, ALIGNED, METHOD, NATIVE, Forwarder, Search, adaptive_score,
                    aligned, configure_torch, historical, inputs, load_verified, models_for, scaler_for, score, score_key)


def safe_load(records, indices, dataset, engine, archives):
    def decode(index):
        row = records[index]
        try:
            if dataset=='genimage':
                return (index, None, aligned(row)), None
            native,upright,image = load_verified(row,archives)
            return (index,historical.baseline_image(engine.adapter.det,native,upright),image), None
        except (OSError,ValueError,Image.DecompressionBombError,zipfile.BadZipFile) as exc:
            return None, dict(index=int(index),id=row['id'],error=repr(exc))
    return list(engine.workers.map(decode,indices))


def batch_scores(batch, dataset, engine, models, pilot, scaler, vectors, logits, r21_models):
    indices = np.array([index for index,_,_ in batch],dtype='int64')
    images = [image for _,_,image in batch]
    if dataset=='genimage':
        original, raw = vectors[indices,0], logits[indices]
    else:
        raw, original = engine.forward((image,0) for image in images)
    search = Search(engine,images,raw)
    start = time.monotonic()
    found, chosen, adaptive = adaptive_score(search,models,scaler,original,pilot)
    adaptive_seconds = time.monotonic()-start
    adaptive_forwards = search.forwards.copy()
    fixed = np.broadcast_to(np.array(pilot['qualities'],dtype='uint8'),chosen.shape)
    fixed_scores = score(models,scaler,original,search.selected(fixed),fixed)
    output = dict(index=indices,start=found.astype('uint8'),q=chosen,probes=search.probes,
                  adaptive_forwards=adaptive_forwards)
    for method, values in ((METHOD,fixed_scores),(ADAPTIVE,adaptive)):
        output.update({score_key(method,seed):array for seed,array in values.items()})
    output['combined_r29_forwards'] = search.forwards.copy()
    if r21_models:
        raw_native,_ = engine.forward(((native,0) for _,native,_ in batch),return_features=False)
        output[score_key(NATIVE,0)],output[score_key(ALIGNED,0)] = raw_native,raw
        all_q = np.broadcast_to(np.arange(75,39,-1), (len(images),36))
        features = np.concatenate((original[:,None],search.selected(all_q)),axis=1)
        output.update({key:array for key,array in historical.predict_new(features,scaler,r21_models).items()
                       if key.startswith('score_')})
    return output,adaptive_seconds


def save_arrays(path,payload):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**payload)
    tmp.replace(path)


def run_shards(ids,out,runner):
    started=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    shards,failures,seconds,adaptive_seconds=[],[],0.,0.
    stride=CFG['shard_rows']
    for start in range(0,len(ids),stride):
        stop=min(start+stride,len(ids))
        file=out/f'shard_{start//stride:05d}.npz'
        marker=file.with_suffix('.json')
        if marker.is_file():
            receipt=read(marker)
            verified(file,receipt['sha256'])
        else:
            now=time.monotonic()
            payload,failed,adaptive=runner(ids[start:stop])
            save_arrays(file,payload)
            receipt=dict(attempted=stop-start,errors=failed,sha256=sha(file),seconds=time.monotonic()-now,
                         adaptive_seconds=adaptive)
            dump(marker,receipt)
        assert receipt['attempted']==stop-start
        failures.extend(receipt['errors'])
        seconds+=receipt['seconds']
        adaptive_seconds+=receipt['adaptive_seconds']
        shards.append(file)
        dump(out/'progress.json',dict(done=stop,total=len(ids),failures=len(failures),seconds=seconds,
                                     adaptive_seconds=adaptive_seconds))
    collected=defaultdict(list)
    for file in shards:
        with np.load(file) as saved:
            for key in saved.files:
                collected[key].append(saved[key])
    payload={key:np.concatenate(values) for key,values in collected.items()}
    assert np.array_equal(payload['index'],np.setdiff1d(ids,[r['index'] for r in failures]))
    assert all(np.isfinite(array).all() for array in payload.values())
    return payload, dict(status='COMPLETE',attempted=len(ids),rows=len(payload['index']),failures=failures,
                         seconds=seconds,adaptive_seconds=adaptive_seconds,seconds_this_run=time.monotonic()-started)


def evaluate(dataset,detector,part,parts):
    started = time.monotonic()
    records, all_ids, receipt, folder, vectors, logits = inputs(dataset,detector)
    ids = np.array_split(all_ids,parts)[part]
    models,pilot = models_for(detector)
    engine = Forwarder(detector,folder)
    scaler = scaler_for(detector)
    r21_models = historical.new_models(detector) if dataset=='aiginow' else {}
    out = ROOT/'evaluation'/dataset/detector/f'part{part}'
    setup_seconds=time.monotonic()-started
    with (historical.Archives() if dataset=='aigibench' else nullcontext(None)) as archives:
        # Open zip handles serially before the thread pool reads from them.
        if archives:
            for archive in sorted({records[i]['archive'] for i in ids}):
                archives.get(archive)

        def runner(indices):
            result,failed,elapsed=defaultdict(list),[],0.
            size=CFG['batch'][dataset]
            for start in range(0,len(indices),size):
                batch=safe_load(records,indices[start:start+size],dataset,engine,archives)
                failed.extend(error for _,error in batch if error is not None)
                ready=[item for item,error in batch if error is None]
                if ready:
                    block, seconds=batch_scores(ready,dataset,engine,models,pilot,scaler,vectors,logits,r21_models)
                    for name,values in block.items():
                        result[name].append(values)
                    elapsed+=seconds
            return {name:np.concatenate(values) for name,values in result.items()},failed,elapsed

        payload, details=run_shards(ids,out,runner)
    engine.close()
    labels=np.array([records[i]['label'] for i in payload['index']])
    dest=out/'scores.npz'
    save_arrays(dest,dict(label=labels,**payload))
    dump(out/'summary.json',dict(details,detector=detector,dataset=dataset,part=part,parts=parts,
         manifest_sha256=receipt['manifest_sha256'],setup_seconds=setup_seconds,d=pilot['d'],
         fallbacks=int((payload['start']==0).sum()),adaptive_jpeg_forwards=int(payload['adaptive_forwards'].sum()),
         probes=int(payload['probes'].sum()),scores_sha256=sha(dest)))


if __name__=='__main__':
    lock()
    configure_torch()
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=CFG['datasets'])
    parser.add_argument('detector')
    parser.add_argument('part',type=int)
    parser.add_argument('parts',type=int)
    args=parser.parse_args()
    evaluate(args.dataset,args.detector,args.part,args.parts)
