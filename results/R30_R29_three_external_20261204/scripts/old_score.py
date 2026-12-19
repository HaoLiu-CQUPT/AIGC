from collections import defaultdict
import argparse

import numpy as np
from PIL import Image
import torch

from run_common import DETECTORS, ROOT, dump, lock, sha
from frozen import configure_torch, historical, load_verified, now_manifest
from data import compress
from external_score import run_shards,save_arrays
from old_framework import isolated_adapter, reconstruct_with_retry, vae_for


@torch.inference_mode()
def main(part,parts):
    records, receipt=now_manifest()
    ids=np.array_split(np.arange(len(records)),parts)[part]
    vae=vae_for()
    adapters={d:isolated_adapter(d) for d in DETECTORS}
    models={d:historical.legacy_models(d) for d in DETECTORS}
    counters=defaultdict(int)

    def runner(indices):
        failed, payload=[],defaultdict(list)
        for start in range(0,len(indices),4):
            views, kept=[],[]
            for index in indices[start:start+4]:
                row=records[index]
                try:
                    _,_,image=load_verified(row,None)
                    q80,_=compress(image,80)
                    restored=reconstruct_with_retry(image,vae,row['vae_seed'],adapters,counters)
                except (OSError,ValueError,Image.DecompressionBombError,torch.cuda.OutOfMemoryError) as error:
                    failed.append(dict(index=int(index),id=row['id'],error=repr(error)))
                    if isinstance(error,torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
                    continue
                views.extend((image,q80,restored))
                kept.append(index)
            if not kept:
                continue
            payload['index'].append(np.array(kept,dtype='int64'))
            for detector,adapter in adapters.items():
                _,features=historical.feature_batches(adapter,[adapter.tf(img) for img in views])
                for key,value in historical.predict_old(features.reshape(len(kept),3,-1),models[detector]).items():
                    payload[f'{detector}_{key}'].append(value)
        return {key:np.concatenate(values) for key,values in payload.items()},failed,0.

    out=ROOT/'evaluation/aiginow/R05'/f'part{part}'
    payload, summary=run_shards(ids,out,runner)
    for adapter in adapters.values():
        adapter.assert_unchanged()
    assert all(not p.requires_grad for p in vae.parameters())
    dest=out/'scores.npz'
    save_arrays(dest,dict(label=[records[i]['label'] for i in payload['index']],**payload))
    dump(out/'summary.json',dict(summary,manifest_sha256=receipt['manifest_sha256'],part=part,parts=parts,
         scores_sha256=sha(dest),**counters))


if __name__=='__main__':
    lock()
    configure_torch()
    parser=argparse.ArgumentParser()
    parser.add_argument('part',type=int)
    parser.add_argument('parts',type=int)
    args=parser.parse_args()
    main(args.part,args.parts)
