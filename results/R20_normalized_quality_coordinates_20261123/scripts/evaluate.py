"""Fixed-0.5 paired evaluation; references reuse verified scores or paired metrics."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from ablation import AblationModel
from inputs import DATASETS, dataset_rows, feature_block, load_scaler, transform
from r07_common import CFG, ROOT, dump, lock, sha
from r07_metrics import MEASURES, metrics
from sources import read, verified

RATES = [*MEASURES, 'AP']
COUNTS = ['N','real_n','fake_n','TN','FP','FN','TP']
SCOPES = {'dda_validation':'dda_validation','a01':'historical_common','genimage':'dda_development_disjoint'}


def checked(y, score):
    out = metrics(y,score)
    assert np.array_equal(np.bincount(2*y+(score>0),minlength=4),[out[k] for k in ['TN','FP','FN','TP']])
    out['AP'] = float(average_precision_score(y,score))
    return out


def cells(y, score, groups):
    out = {name:checked(y[mask],score[mask]) for name,mask in groups.items()}
    if len(groups)>1:
        out['MACRO'] = dict.fromkeys(COUNTS,np.nan) | {
            k:float(np.mean([v[k] for name,v in out.items() if name!='ALL'])) for k in RATES}
    return out


def infer(det, catalog, ids, features):
    nets={}
    for item in catalog:
        if item['reference']:
            continue
        net=AblationModel(CFG['detectors'][det],item['variant'],CFG['relative_low_qualities'])
        checkpoint=verified(Path(item['task'])/'best_bacc.pt',item['hashes']['best_bacc.pt'])
        net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'])
        nets[item['variant'],item['seed']]=net.cuda().eval()
    scores={key:np.full(len(ids),np.nan,np.float32) for key in nets}
    scalers={s:load_scaler(s,det)[1] for s in CFG['scalers']}
    with torch.inference_mode():
        for off in range(0,len(ids),512):
            selection=ids[off:off+512]
            raw=feature_block(features,selection)
            for scaler,standardizer in scalers.items():
                x=torch.from_numpy(transform(standardizer,raw)).cuda()
                for key,net in nets.items():
                    if not key[0].startswith(scaler+'_'):
                        continue
                    value=net(x)[0].cpu().numpy()
                    if off==0:
                        assert np.array_equal(value,net(x)[0].cpu().numpy())
                    scores[key][off:off+len(selection)]=value
            if off%10240==0:
                print('FORWARD',det,off,len(ids),flush=True)
    assert all(np.isfinite(s).all() for s in scores.values())
    return scores


def evaluate(det,dataset,catalog,out):
    rr,valid,folder=dataset_rows(det,dataset)
    if dataset=='dda_validation':
        valid &= np.asarray([r['role']=='validation' for r in rr])
    ids=np.flatnonzero(valid)
    y=np.asarray([rr[i]['label'] for i in ids],dtype=int)
    assert len(ids)=={'dda_validation':5000,'a01':152581,'genimage':99991}[dataset]
    groups={'ALL':np.ones(len(ids),bool)}
    if dataset!='dda_validation':
        gen=np.asarray([rr[i]['generator'] for i in ids])
        groups.update({g:gen==g for g in sorted(set(gen))})
        assert len(groups)=={'a01':18,'genimage':9}[dataset]
    scores={}
    if dataset=='dda_validation':
        for item in catalog:
            if item['reference']:
                continue
            name='validation_predictions_bacc.npz'
            with np.load(verified(Path(item['task'])/name,item['hashes'][name])) as saved:
                assert np.array_equal(saved['index'],ids) and np.array_equal(saved['label'],y)
                scores[item['variant'],item['seed']]=saved['score'].copy()
    else:
        receipt=read(ROOT/'preflight.json')['detectors'][det]['datasets'][dataset]
        h=np.load(verified(folder/'features.npy',receipt['features_sha256']),mmap_mode='r')
        scores=infer(det,catalog,ids,h)
    upstream=Path(CFG['r17'])/'evaluation'/det
    summary=read(upstream/'summary.json')
    name=f'{dataset}_scores.npz'
    with np.load(verified(upstream/name,summary['files'][name])) as saved:
        assert np.array_equal(saved['index'],ids) and np.array_equal(saved['label'],y)
        for item in catalog:
            if item['reference']:
                key=(item['variant'],item['seed'])
                scores[key]=saved[f'{key[0]}_{key[1]}'].copy()
    values=[]
    for item in catalog:
        variant,seed=item['variant'],item['seed']
        score=scores[variant,seed]
        meta=dict(detector=det,dataset=dataset,scope=SCOPES[dataset],scaler=item['scaler'],
                  variant=variant,seed=seed,epoch=item['epoch'],threshold_logit=0)
        values.extend(dict(meta,group=name,**result) for name,result in cells(y,score,groups).items())

    # R16 has same verified DDA/A01/GenImage manifests and same frozen native/R05 references.
    side=Path(CFG['r16'])
    name='per_seed_generator_metrics.csv'
    native=pd.read_csv(verified(side/name,read(side/'completion.json')['files'][name]))
    native=native[(native.detector==det)&(native.dataset==dataset)&(native.scope==SCOPES[dataset])&
                  native.method.isin(['native_full','R05_full_framework'])].copy()
    assert len(native)==4*(len(groups)+(dataset!='dda_validation')) and (native.threshold_logit==0).all()
    for row in native.itertuples(index=False):
        if row.group!='MACRO':
            yy=y[groups[row.group]]
            assert (len(yy),int((yy==0).sum()),int((yy==1).sum()))==(row.N,row.real_n,row.fake_n)
        for scaler in CFG['scalers']:
            data=row._asdict()
            data['variant']=data.pop('method')
            data['scaler']=scaler
            values.append(data)
    frame=pd.DataFrame(values)
    lookup=frame.set_index(['scaler','variant','seed','group'],verify_integrity=True)
    paired=[]
    for row in frame.itertuples(index=False):
        if row.variant not in CFG['variants']:
            continue
        controls=[('native_full',0),('R05_full_framework',row.seed),
                  (f'{row.scaler}_baseline',row.seed),(f'{row.scaler}_quality_gaps',row.seed)]
        if row.variant.endswith('_weighted01'):
            controls.append((f'{row.scaler}_uniform01',row.seed))
        for reference,seed in controls:
            old=lookup.loc[row.scaler,reference,seed,row.group]
            if row.group!='MACRO':
                assert (row.N,row.real_n,row.fake_n)==(old.N,old.real_n,old.fake_n)
            keys=['detector','dataset','scope','scaler','variant','seed','epoch','group','threshold_logit']
            paired.append(dict({k:getattr(row,k) for k in keys},reference=reference,reference_seed=seed,
                               reference_epoch=old.epoch,**{f'delta_{m}':getattr(row,m)-old[m] for m in [*COUNTS,*RATES]}))
    paired=pd.DataFrame(paired)
    for name in COUNTS:
        frame[name]=frame[name].astype('Int64')
        paired['delta_'+name]=paired['delta_'+name].astype('Int64')
    frame.to_csv(out/f'{dataset}_metrics.csv',index=False)
    paired.to_csv(out/f'{dataset}_paired.csv',index=False)
    np.savez_compressed(out/f'{dataset}_scores.npz',index=ids,label=y,
                        **{f'{k[0]}_{k[1]}':s for k,s in scores.items()})
    return dict(eligible=len(ids),excluded_from_source=len(rr)-len(ids),new_feature_failures=0,
                reference_sample_identity_verified=True,validation_native_R05_AP_available=dataset!='dda_validation')


def main():
    lock()
    det=sys.argv[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    frozen=read(ROOT/'development_freeze.json')
    assert frozen['status']=='FROZEN' and frozen['trained_tasks']==60
    catalog=[x for x in read(verified(ROOT/'model_catalog.json',frozen['catalog_sha256'])) if x['detector']==det]
    assert len(catalog)==24
    out=ROOT/'evaluation'/det
    out.mkdir(parents=True,exist_ok=True)
    counts={dataset:evaluate(det,dataset,catalog,out) for dataset in DATASETS}
    dump(out/'summary.json',dict(status='COMPLETE',detector=det,models=len(catalog),scope_counts=counts,
                                 files={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.csv','.npz')}))


if __name__=='__main__':
    main()
