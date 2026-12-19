"""Score R36 arms with independent searches and per-image memoization."""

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
from bank import adaptive,plan,signature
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


def frozen_models(detector):
    freeze=metadata(ROOT/'development_freeze.json')
    assert freeze['status']=='FROZEN' and freeze['trained_tasks']==87
    verified(ROOT/'selection_freeze.json',freeze['selection_freeze_sha256'])
    catalog=metadata(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    chosen=freeze['chosen'][detector]
    pilots={arm:plan[detector][key] for arm,key in chosen.items()}
    assert pilots['d09']['d']==.09 and pilots['larger_d']['d']>.09
    models={}
    for arm,key in chosen.items():
        for row in catalog:
            if row['detector']!=detector or row['variant']!=key:continue
            weights=verified(ROOT/row['task']/'best_bacc.pt',row['files']['best_bacc.pt'])
            loaded=torch.load(weights,map_location='cpu',weights_only=True)
            assert loaded['selection_sha256']==row['selection_sha256']==signature(detector,key)
            assert loaded['seed']==row['seed'] and loaded['epoch']==row['selected_epoch']
            assert loaded['threshold']==row['crossing_d']==pilots[arm]['d']
            model=AdaptiveConv(CFG['detectors'][detector],'fixed')
            model.load_state_dict(loaded['model'])
            models[arm,row['seed']]=model.to('cuda:0').eval().requires_grad_(False)
    assert set(models)=={(arm,seed) for arm in CFG['variants'] for seed in CFG['seeds']}
    return models,pilots,freeze['selection_freeze_sha256']


def evaluate(dataset,detector):
    tick=time.monotonic()
    records,indices,references,receipt,folder,_=comparison_inputs(dataset,detector)
    models,pilot,signature=frozen_models(detector)
    engine=NativeForwarder(detector,folder)
    assert engine.preprocess==pilot["d09"]["preprocessing"]
    scaler=frozen.scaler_for(detector)
    out=ROOT/'evaluation'/dataset/detector
    out.mkdir(parents=True,exist_ok=True)
    setup=dict(dataset=dataset,detector=detector,manifest_sha256=receipt['manifest_sha256'],
               development_freeze_sha256=sha(ROOT/'development_freeze.json'),calibration_sha256=signature,
               d={k:v['d'] for k,v in pilot.items()}, fallback_grid={k:v['qualities'] for k,v in pilot.items()},preprocessing=engine.preprocess,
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
                    payload=dict(index=np.asarray(live,dtype='int64'))
                    for arm,original,response,details in adaptive(engine,images,pilot):
                        payload['native_logit']=details['native_logit']
                        for f in ('q','start','probes','jpeg_forwards'):
                            payload[arm+'_'+f]=details[f]
                        models_arm={k:v for k,v in models.items() if k[0]==arm}
                        payload.update({score_key(*key):values for key,values in
                                      score(models_arm,scaler,original,response,details['q']).items()})
                    seconds+=time.monotonic()-t0
                    for name,values in payload.items():
                        chunks[name].append(values)
            arrays={key:np.concatenate(parts) for key,parts in chunks.items()}
            if not arrays:
                dump(out/'decode_failure.json',dict(errors=failures))
                raise RuntimeError('All rows in shard failed')
            return arrays,failures,seconds

        try:
            payload,stats=r30_score.run_shards(indices,out,run)
        finally:
            engine.close()
    diagnostic={}
    labels=np.asarray([records[i]['label'] for i in payload['index']])
    for arm,opt in pilot.items():
        found=payload[arm+'_start']
        q=payload[arm+'_q']
        assert np.all(np.diff(q.astype('int16'),axis=1)<0)
        assert np.all(q[found==0]==opt['qualities'])
        assert np.array_equal(q[found>0,0],found[found>0])
        diagnostic[arm]=dict(fallback_images=int((found==0).sum()),
            fallback_real_rate=float((found[labels==0]==0).mean()),fallback_fake_rate=float((found[labels==1]==0).mean()),
            mean_probes=float(payload[arm+'_probes'].mean()),mean_additional_jpeg_forwards=float(payload[arm+'_jpeg_forwards'].mean()))
    archive=out/'scores.npz'
    ids=payload['index']
    archived=references[NATIVE,0][np.searchsorted(indices,ids)]
    native=payload['native_logit']
    r30_score.save_arrays(archive,dict(label=np.array([records[i]['label'] for i in ids]),**payload))
    dump(out/'summary.json',dict(**stats,**setup,scores_sha256=sha(archive),
                                 diagnostics=diagnostic,
                                 old_native_max_abs_logit_difference=float(np.max(np.abs(native-archived))),
                                 old_native_prediction_disagreements=int(((native>0)!=(archived>0)).sum()),
                                 seconds_with_setup=time.monotonic()-tick))


if __name__=='__main__':
    external_lock()
    configure_torch()
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=DATASETS)
    parser.add_argument('detector',choices=CFG['detectors'])
    args=parser.parse_args()
    evaluate(args.dataset,args.detector)
