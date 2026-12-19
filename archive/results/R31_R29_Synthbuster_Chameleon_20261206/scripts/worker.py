from argparse import ArgumentParser
from collections import defaultdict
import time

import numpy as np
from PIL import Image

from inputs import (ADAPTIVE, ALIGNED, PARAMS, SEEDS, Forwarder, adaptive_score, dump, lock,
                    models_for, out_folder, paths, r26, reference, scaler_for, score_key, sha)
from data import configure_torch
from evaluate import Search
from external_score import run_shards, save_arrays


def score(dataset,detector,part,parts):
    started=time.monotonic()
    records,all_ids,refs,receipt=reference(dataset,detector)
    ids=all_ids[part::parts]
    positions=np.searchsorted(all_ids,ids)
    assert np.array_equal(all_ids[positions],ids)
    engine=Forwarder(detector,paths(detector,'a01')[2])
    models,pilot=models_for(detector)
    scaler=scaler_for(detector)
    base=refs[ALIGNED,0]
    out=out_folder(dataset,detector,part)

    def decode(index):
        try:
            return (index,r26.images(records[index])[2]),None
        except (OSError,ValueError,Image.DecompressionBombError) as exc:
            return None,dict(index=int(index),id=records[index]['id'],error=repr(exc))

    def evaluate(indices):
        payload,failures,elapsed=defaultdict(list),[],0.
        for start in range(0,len(indices),PARAMS['batch']):
            part=indices[start:start+PARAMS['batch']]
            batch=list(engine.workers.map(decode,part))
            failures.extend(error for _,error in batch if error is not None)
            valid=[record for record,error in batch if error is None]
            if not valid:
                continue
            live_indices, images=zip(*valid)
            live_indices=np.asarray(live_indices,dtype='int64')
            raw,original=engine.forward((image,0) for image in images)
            reference_logits=base[np.searchsorted(all_ids,live_indices)]
            np.testing.assert_allclose(raw,reference_logits,atol=2e-3,rtol=2e-4)
            search=Search(engine,images,reference_logits)
            tick=time.monotonic()
            found,choices,scores=adaptive_score(search,models,scaler,original,pilot)
            elapsed+=time.monotonic()-tick
            batch_results=dict(index=live_indices,start=found.astype('uint8'),q=choices,probes=search.probes,
                               forwards=search.forwards,aligned_replay_abs_error=np.abs(raw-reference_logits))
            batch_results.update({score_key(ADAPTIVE,seed):scores[seed] for seed in SEEDS})
            for key,data in batch_results.items():
                payload[key].append(data)
        return {key:np.concatenate(items) for key,items in payload.items()},failures,elapsed

    values,summary=run_shards(ids,out,evaluate)
    engine.close()
    dest=out/'scores.npz'
    save_arrays(dest,dict(label=[records[i]['label'] for i in values['index']],**values))
    dump(out/'summary.json',dict(summary,dataset=dataset,detector=detector,part=part,parts=parts,
         manifest_sha256=receipt['manifest_sha256'],d=pilot['d'],fixed_qualities=pilot['qualities'],
         fallback=int((values['start']==0).sum()),search_probes=int(values['probes'].sum()),
         adaptive_jpeg_forwards=int(values['forwards'].sum()),max_aligned_logit_error=float(values['aligned_replay_abs_error'].max()),
         seconds_with_setup=time.monotonic()-started,scores_sha256=sha(dest)))


if __name__=='__main__':
    lock()
    configure_torch()
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=PARAMS['datasets'])
    parser.add_argument('detector')
    parser.add_argument('part',type=int)
    parser.add_argument('parts',type=int)
    args=parser.parse_args()
    score(args.dataset,args.detector,args.part,args.parts)
