from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

from ablation import AblationModel
from inputs import feature_block, load_scaler, read, residual_folder, source_rows, transform, verified
from r07_common import CFG, ROOT, dump, lock, sha
from r07_metrics import MEASURES, metrics

COUNTS = ['N','real_n','fake_n','TN','FP','FN','TP']
RATES = [*MEASURES,'AP']
BASE = 'r16_baseline'
NATIVE = 'native_full'


def frozen_scores(detector, catalog, features, residual, ids):
    scaler = load_scaler(detector)
    nets = {}
    for item in catalog:
        net = AblationModel(CFG['detectors'][detector],item['variant'],CFG['relative_low_qualities'])
        model = verified(Path(item['task'])/'best_bacc.pt',item['hashes']['best_bacc.pt'])
        state = torch.load(model,map_location='cpu',weights_only=True)['state_dict']
        net.load_state_dict(state)
        nets[item['variant'],item['seed'],item['epoch']] = net.cuda().eval()
    scores = {key:np.full(len(features),np.nan,np.float32) for key in nets}
    with torch.inference_mode():
        for offset in range(0,len(ids),512):
            batch = ids[offset:offset+512]
            direct = torch.from_numpy(transform(scaler,feature_block(features,batch))).cuda()
            pixels = torch.from_numpy(transform(scaler,feature_block(features,batch,residual))).cuda()
            for key, net in nets.items():
                tensor = pixels if net.pixel else direct
                value = net(tensor)[0].cpu().numpy()
                if offset==0:
                    assert np.array_equal(value,net(tensor)[0].cpu().numpy()), key
                scores[key][batch] = value
    assert all(np.isfinite(score[ids]).all() for score in scores.values())
    return scores


def evaluate(detector, records, scopes, scores, generators):
    y = np.asarray([r['label'] for r in records])
    gen = np.asarray([r['generator'] for r in records])
    values = []
    for scope, mask in scopes.items():
        groups = {'ALL':mask}
        groups.update({g:mask & ((y==0)|(gen==g)) for g in generators})
        for group, selected in groups.items():
            n = int(mask.sum()) if group=='ALL' else int(mask.sum())//5
            assert selected.sum()==n
        for (method,seed,epoch), scores1 in scores.items():
            meta = dict(dataset='synthbuster',scope=scope,detector=detector,method=method,seed=seed,
                        epoch=epoch,threshold_logit=0)
            cells = []
            for group, mask1 in groups.items():
                label, score = y[mask1], scores1[mask1]
                summary = metrics(label,score)
                summary['AP'] = float(average_precision_score(label,score))
                counts = np.bincount(2*label+(score>0),minlength=4)
                assert np.array_equal(counts,[summary[k] for k in ['TN','FP','FN','TP']])
                cells.append(dict(meta,group=group,**summary))
            macro = {rate:float(np.mean([cell[rate] for cell in cells[1:]])) for rate in RATES}
            values.extend([*cells,dict(meta,group='MACRO',**dict.fromkeys(COUNTS),**macro)])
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
    records, _ = source_rows()
    samples = read(ROOT/'sample_lock.json')
    scopes = {name:np.load(verified(ROOT/'scope_masks'/f'{name}.npy',meta['sha256']))
              for name,meta in samples['scopes'].items()}
    ids = np.flatnonzero(np.logical_or.reduce(list(scopes.values())))
    from inputs import R15
    folder = R15/'features'/detector
    preflight = read(ROOT/'preflight.json')
    source = preflight['detectors'][detector]
    raw = np.load(verified(folder/'logits.npy',source['logits_sha256']))
    features = np.load(verified(folder/'features.npy',source['features_sha256']),mmap_mode='r')
    residual_path = residual_folder(detector)
    receipt = read(residual_path/'completion.json')
    residual = np.load(verified(residual_path/'features.npy',receipt['features_sha256']),mmap_mode='r')
    assert residual.shape==(len(records),8,CFG['detectors'][detector])
    scores = frozen_scores(detector,catalog,features,residual,ids)
    scores[NATIVE,0,0] = raw[:,14]
    scores['native_aligned',0,0] = raw[:,0]
    frame, paired = evaluate(detector,records,scopes,scores,preflight['generators'])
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
