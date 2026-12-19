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
from evaluate import Search, adaptive_score, models_for
from shared import Forwarder, original_logits
from data import configure_torch, aligned
from external_sources import ALIGNED, r31_inputs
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



def evaluate(dataset,detector):
    tick=time.monotonic()
    records,indices,references,receipt,folder,vectors=comparison_inputs(dataset,detector)
    models,pilot=models_for(detector)
    assert pilot['d']==CFG['detector_d'][detector] and pilot['initial_quality']==CFG['expected_q'][detector]
    engine=Forwarder(detector,folder)
    scaler=frozen.scaler_for(detector)
    cache=dataset in ('a01','genimage')
    if cache:
        if dataset=='a01':
            verified(folder/'features.npy',receipt['features_sha256'])
        logits=original_logits(folder,len(records))
    out=ROOT/'evaluation'/dataset/detector
    out.mkdir(parents=True,exist_ok=True)
    setup=dict(dataset=dataset,detector=detector,manifest_sha256=receipt['manifest_sha256'],
               development_freeze_sha256=sha(ROOT/'development_freeze.json'),
               d=pilot['d'],fallback_grid=pilot['qualities'],preprocessing='R29_aligned',
               augmentation=False,adaptive=True)
    marker=out/'execution_plan.json'
    if marker.exists():
        assert metadata(marker)==setup
    else:
        dump(marker,setup)
    with (aigibench_archives(records,indices) if dataset=='aigibench' else nullcontext()) as archives:
        def decode(index):
            row=records[index]
            try:
                if cache:
                    image=aligned(row)
                elif dataset in ('synthbuster','chameleon'):
                    image=r31_inputs.r26.images(row)[2]
                else:
                    image=frozen.load_verified(row,archives)[2]
                return (index,image),None
            except (OSError,ValueError,Image.DecompressionBombError,BadZipFile) as error:
                return None,dict(index=int(index),id=row['id'],error=repr(error))

        def run(ids):
            chunks,failures=defaultdict(list),[]
            seconds=0.
            size=24 if dataset=='aigibench' else CFG['online_batch']
            for position in range(0,len(ids),size):
                decoded=list(engine.workers.map(decode,ids[position:position+size]))
                failures.extend(error for _,error in decoded if error is not None)
                ready=[pair for pair,error in decoded if error is None]
                if not ready: continue
                live,images=zip(*ready)
                live=np.asarray(live,dtype='int64')
                if cache:
                    raw,original=logits[live],vectors[live,0]
                else:
                    raw,original=engine.forward((image,0) for image in images)
                if dataset in ('synthbuster','chameleon'):
                    ref=references[ALIGNED,0][np.searchsorted(indices,live)]
                    np.testing.assert_allclose(raw,ref,atol=2e-3,rtol=2e-4)
                    raw=ref
                search=Search(engine,images,raw)
                start=time.monotonic()
                found,chosen,scores=adaptive_score(search,models,scaler,original,pilot)
                seconds+=time.monotonic()-start
                payload=dict(index=live,q=chosen,start=found,probes=search.probes,jpeg_forwards=search.forwards)
                payload.update({score_key(CFG['external'],seed):values for seed,values in scores.items()})
                for k,v in payload.items(): chunks[k].append(v)
            if not chunks:
                dump(out/'decode_failure.json',dict(errors=failures))
                raise RuntimeError('All rows failed in shard')
            return {k:np.concatenate(v) for k,v in chunks.items()},failures,seconds

        try:
            payload,stats=r30_score.run_shards(indices,out,run)
        finally:
            engine.close()
    labels=np.asarray([records[i]['label'] for i in payload['index']])
    found,q=payload['start'],payload['q']
    assert np.all(np.diff(q.astype('int16'),axis=1)<0)
    assert np.all(q[found==0]==pilot['qualities'])
    assert np.array_equal(q[found>0,0],found[found>0])
    diagnostics=dict(fallback_images=int((found==0).sum()),
        fallback_real_rate=float((found[labels==0]==0).mean()),fallback_fake_rate=float((found[labels==1]==0).mean()),
        mean_probes=float(payload['probes'].mean()),mean_jpeg_forwards=float(payload['jpeg_forwards'].mean()))
    archive=out/'scores.npz'
    r30_score.save_arrays(archive,dict(label=labels,**payload))
    dump(out/'summary.json',dict(**stats,**setup,scores_sha256=sha(archive),diagnostics=diagnostics,
                                 seconds_with_setup=time.monotonic()-tick))


if __name__=='__main__':
    external_lock()
    configure_torch()
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=DATASETS)
    parser.add_argument('detector',choices=CFG['detectors'])
    args=parser.parse_args()
    evaluate(args.dataset,args.detector)
