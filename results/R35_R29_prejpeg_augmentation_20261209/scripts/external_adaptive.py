"""Score both R35 arms with the same clean R29-style adaptive features."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from threading import Lock
import time
from zipfile import BadZipFile

import numpy as np
from PIL import Image
import torch

from r07_common import CFG, ROOT, dump, metadata, sha, verified
from external_sources import DATASETS, NATIVE, comparison_inputs, external_lock, frozen, r30_score, score_key
from feature_cache import extract, pilot_for
from native_jpeg import NativeForwarder
from data import configure_torch
from evaluate import score
from selection import AdaptiveConv


class LockedZip:
    def __init__(self, archive):
        self.archive=archive
        self.lock=Lock()

    def read(self, member):
        with self.lock:
            return self.archive.read(member)


@contextmanager
def aigibench_archives(records, indices):
    with frozen.historical.Archives() as opened:
        names=sorted({records[i]['archive'] for i in indices})
        yield {name:LockedZip(opened.get(name)) for name in names}


def score_lane(indices,out,worker,lane,lanes):
    """Fill just the missing shard files assigned to this worker."""
    assert 0<=lane<lanes
    stride=r30_score.CFG['shard_rows']
    folds=list(range(0,len(indices),stride))
    progress=out/'repair_parts'
    name=f'lane{lane}_of{lanes}'
    assigned=[(number,start) for number,start in enumerate(folds) if number%lanes==lane
              and not (out/f'shard_{number:05d}.json').exists()]
    processed=0
    tick=time.monotonic()
    for number,start in assigned:
        rows=indices[start:start+stride]
        path=out/f'shard_{number:05d}.npz'
        started=time.monotonic()
        payload,errors,adaptive=worker(rows)
        if errors:
            dump(progress/f'{name}_failure.json',dict(shard=number,errors=errors))
            raise RuntimeError(f'Archive recovery still failed for shard {number}')
        assert np.array_equal(payload['index'],rows)
        r30_score.save_arrays(path,payload)
        dump(path.with_suffix('.json'),dict(attempted=len(rows),errors=[],sha256=sha(path),
                                           seconds=time.monotonic()-started,adaptive_seconds=adaptive))
        processed+=len(rows)
        dump(progress/f'{name}_progress.json',dict(rows=processed,shard=number,
                                                   seconds=time.monotonic()-tick))
    return progress/f'{name}.json',processed


def frozen_models(detector):
    freeze=metadata(ROOT/'development_freeze.json')
    assert freeze['status']=='FROZEN' and freeze['trained_tasks']==30
    verified(ROOT/'selection_freeze.json',freeze['selection_freeze_sha256'])
    catalog=metadata(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    pilot,signature=pilot_for(detector)
    models={}
    for row in catalog:
        if row['detector']!=detector:
            continue
        weights=verified(ROOT/row['task']/'best_bacc.pt',row['files']['best_bacc.pt'])
        loaded=torch.load(weights,map_location='cpu',weights_only=True)
        assert loaded['selection_sha256']==row['selection_sha256']==signature
        assert loaded['seed']==row['seed'] and loaded['epoch']==row['selected_epoch']
        assert loaded['threshold']==row['crossing_d']==pilot['d']
        model=AdaptiveConv(CFG['detectors'][detector],'fixed')
        model.load_state_dict(loaded['model'])
        models[row['variant'],row['seed']]=model.to('cuda:0').eval().requires_grad_(False)
    assert set(models)=={(arm,seed) for arm in CFG['variants'] for seed in CFG['seeds']}
    return models,pilot,signature


def evaluate(dataset,detector,repair_lane=None):
    tick=time.monotonic()
    records,indices,references,receipt,folder,_=comparison_inputs(dataset,detector)
    models,pilot,signature=frozen_models(detector)
    engine=NativeForwarder(detector,folder)
    scaler=frozen.scaler_for(detector)
    out=ROOT/'evaluation'/dataset/detector
    out.mkdir(parents=True,exist_ok=True)
    setup=dict(dataset=dataset,detector=detector,manifest_sha256=receipt['manifest_sha256'],
               development_freeze_sha256=sha(ROOT/'development_freeze.json'),calibration_sha256=signature,
               d=pilot['d'], fallback_grid=pilot['qualities'],preprocessing=engine.preprocess,
               augmentation=False,adaptive=True)
    plan=out/'execution_plan.json'
    if plan.exists():
        assert metadata(plan)==setup
    else:
        dump(plan,setup)
    with (aigibench_archives(records,indices) if dataset=='aigibench' else nullcontext()) as archives:
        def decode(index):
            row=records[index]
            try:
                return (index,engine.process(row,archives)),None
            except (OSError,ValueError,Image.DecompressionBombError,BadZipFile) as error:
                return None,dict(index=int(index),id=row['id'],error=repr(error))

        engine.process(records[indices[0]],archives,verify_split=True)

        def run(ids):
            chunks,failures=defaultdict(list),[]
            seconds=0.
            batch_size=24 if dataset=='aigibench' else CFG['online_batch']
            for position in range(0,len(ids),batch_size):
                decoded=list(engine.workers.map(decode,ids[position:position+batch_size]))
                failures.extend(error for _,error in decoded if error is not None)
                ready=[pair for pair,error in decoded if error is None]
                if ready:
                    live,images=zip(*ready)
                    t0=time.monotonic()
                    original,response,payload=extract(engine,images,pilot,adaptive=True)
                    seconds+=time.monotonic()-t0
                    payload['index']=np.asarray(live,dtype='int64')
                    payload.update({score_key(*key):values for key,values in
                                    score(models,scaler,original,response,payload['q']).items()})
                    for name,values in payload.items():
                        chunks[name].append(values)
            arrays={key:np.concatenate(parts) for key,parts in chunks.items()}
            if not arrays:
                arrays=dict(index=np.empty(0,dtype='int64'),q=np.empty((0,8),dtype='uint8'),
                            native_logit=np.empty(0,dtype='float32'),start=np.empty(0,dtype='uint8'),
                            probes=np.empty(0,dtype='uint8'),jpeg_forwards=np.empty(0,dtype='uint8'),
                            **{score_key(*key):np.empty(0,dtype='float32') for key in models})
            return arrays,failures,seconds

        try:
            if repair_lane is None:
                payload,stats=r30_score.run_shards(indices,out,run)
            else:
                assert dataset=='aigibench'
                marker,processed=score_lane(indices,out,run,*repair_lane)
        finally:
            engine.close()
    if repair_lane is not None:
        dump(marker,dict(status='COMPLETE',rows=processed,seconds=time.monotonic()-tick))
        return
    found=payload['start']
    assert np.all(np.diff(payload['q'].astype('int16'),axis=1)<0)
    assert np.all(payload['q'][found==0]==pilot['qualities'])
    assert np.array_equal(payload['q'][found>0,0],found[found>0])
    archive=out/'scores.npz'
    ids=payload['index']
    archived=references[NATIVE,0][np.searchsorted(indices,ids)]
    native=payload['native_logit']
    r30_score.save_arrays(archive,dict(label=np.array([records[i]['label'] for i in ids]),**payload))
    dump(out/'summary.json',dict(**stats,**setup,scores_sha256=sha(archive),
                                 fallback_images=int((found==0).sum()),mean_probes=float(payload['probes'].mean()),
                                 mean_jpeg_forwards=float(payload['jpeg_forwards'].mean()),
                                 old_native_max_abs_logit_difference=float(np.max(np.abs(native-archived))),
                                 old_native_prediction_disagreements=int(((native>0)!=(archived>0)).sum()),
                                 seconds_with_setup=time.monotonic()-tick))


if __name__=='__main__':
    external_lock()
    configure_torch()
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=DATASETS)
    parser.add_argument('detector',choices=CFG['detectors'])
    parser.add_argument('--repair-lane',nargs=2,type=int)
    args=parser.parse_args()
    evaluate(args.dataset,args.detector,args.repair_lane)
