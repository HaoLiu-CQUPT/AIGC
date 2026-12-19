from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

from ablation import AblationModel
from inputs import load_scaler, part_dir, read, records, shard_ranges, transform, verified
from r07_common import CFG, ROOT, dump, lock, sha
from r07_metrics import MEASURES, metrics

COUNTS = ['N','real_n','fake_n','TN','FP','FN','TP']
RATES = [*MEASURES,'AP']
BASE = 'r16_baseline'
NATIVE = 'native_full'


def frozen_scores(detector, catalog, ids, count):
    scaler = load_scaler(detector)
    nets = {}
    for item in catalog:
        net = AblationModel(CFG['detectors'][detector],item['variant'],CFG['relative_low_qualities'])
        model = verified(Path(item['task'])/'best_bacc.pt',item['hashes']['best_bacc.pt'])
        state = torch.load(model,map_location='cpu',weights_only=True)['state_dict']
        net.load_state_dict(state)
        nets[item['variant'],item['seed'],item['epoch']] = net.cuda().eval()
    scores = {key:np.full(count,np.nan,np.float32) for key in nets}
    scores[NATIVE,0,0] = np.full(count,np.nan,np.float32)
    scores['native_aligned',0,0] = np.full(count,np.nan,np.float32)
    with torch.inference_mode():
        for shard,(start,end) in enumerate(shard_ranges(count)):
            folder = part_dir(detector,shard)
            receipt = read(folder/'completion.json')
            features = np.load(verified(folder/'features.npy',receipt['files']['features.npy']),mmap_mode='r')
            logits = np.load(verified(folder/'logits.npy',receipt['files']['logits.npy']),mmap_mode='r')
            assert len(features)==len(logits)==end-start
            eligible = ids[(ids>=start)&(ids<end)]
            scores[NATIVE,0,0][eligible] = logits[eligible-start,1]
            scores['native_aligned',0,0][eligible] = logits[eligible-start,0]
            for offset in range(0,len(eligible),512):
                batch = eligible[offset:offset+512]
                h = np.asarray(features[batch-start])
                direct = torch.from_numpy(transform(scaler,h[:,:9])).cuda()
                pixels = torch.from_numpy(transform(scaler,np.concatenate([h[:,:1],h[:,9:]],axis=1))).cuda()
                for key,net in nets.items():
                    tensor = pixels if net.pixel else direct
                    value = net(tensor)[0].cpu().numpy()
                    if offset==0 and shard==0:
                        assert np.array_equal(value,net(tensor)[0].cpu().numpy()), key
                    scores[key][batch] = value
    assert all(np.isfinite(score[ids]).all() for score in scores.values())
    return scores


def evaluate(detector, manifest, scopes, scores):
    y = np.asarray([r['label'] for r in manifest])
    values = []
    for scope, mask in scopes.items():
        label = y[mask]
        for (method,seed,epoch), scores1 in scores.items():
            meta = dict(dataset='chameleon',scope=scope,detector=detector,method=method,seed=seed,
                        epoch=epoch,threshold_logit=0,group='ALL')
            score = scores1[mask]
            summary = metrics(label,score)
            summary['AP'] = float(average_precision_score(label,score))
            counts = np.bincount(2*label+(score>0),minlength=4)
            assert np.array_equal(counts,[summary[k] for k in ['TN','FP','FN','TP']])
            values.append(dict(meta,**summary))
    frame = pd.DataFrame(values)
    lookup = frame.set_index(['scope','method','seed','group'],verify_integrity=True)
    pairs = []
    for row in frame.itertuples(index=False):
        if row.seed==0:
            continue
        for reference, seed in [(NATIVE,0),(BASE,row.seed)]:
            if row.method==reference:
                continue
            old = lookup.loc[row.scope,reference,seed,row.group]
            keys = ('dataset','scope','detector','method','seed','epoch','group','threshold_logit')
            pairs.append(dict({k:getattr(row,k) for k in keys},reference=reference,reference_epoch=old.epoch,
                              **{f'delta_{key}':getattr(row,key)-old[key] for key in [*COUNTS,*RATES]}))
    paired = pd.DataFrame(pairs)
    for key in COUNTS:
        frame[key] = frame[key].astype('Int64')
        paired['delta_'+key] = paired['delta_'+key].astype('Int64')
    return frame, paired


def main():
    lock()
    detector = sys.argv[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    frozen = read(ROOT/'development_freeze.json')
    assert frozen['status']=='FROZEN'
    catalog = [item for item in read(verified(ROOT/'model_catalog.json',frozen['catalog_sha256']))
               if item['detector']==detector]
    assert len(catalog)==39
    manifest = records()
    samples = read(ROOT/'sample_lock.json')
    scopes = {name:np.load(verified(ROOT/'scope_masks'/f'{name}.npy',meta['sha256']))
              for name,meta in samples['scopes'].items()}
    ids = np.flatnonzero(np.logical_or.reduce(list(scopes.values())))
    scores = frozen_scores(detector,catalog,ids,len(manifest))
    frame, paired = evaluate(detector,manifest,scopes,scores)
    out = ROOT/'evaluation'/detector
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'metrics.csv',index=False)
    paired.to_csv(out/'paired_differences.csv',index=False)
    np.savez_compressed(out/'scores.npz',indices=ids,**{f'{key[0]}_seed{key[1]}':value[ids] for key,value in scores.items()})
    files = {name:sha(out/name) for name in ['metrics.csv','paired_differences.csv','scores.npz']}
    dump(out/'summary.json',dict(status='COMPLETE',detector=detector,models=len(scores),files=files,
                                 metric_rows=len(frame),pair_rows=len(paired),
                                 scopes={name:int(mask.sum()) for name,mask in scopes.items()}))
    print('EVALUATED',detector,len(scores),len(ids),flush=True)


if __name__=='__main__':
    main()
