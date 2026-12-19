from base38 import *
from heads import DETS,ARMS,model,coordinates,predict,scaler_for,torch,R29
from report import development_baselines
from external_sources import R30,R21
from statistics_r21 import cells,classify_metrics,COUNTS,RATES
import pandas as pd,shutil
def fixed(ds,d,ids,y):
    if ds=='chameleon':
        z=np.load(verified(OUT/f'fixed_{d}.npz',metadata(OUT/f'fixed_{d}.json')['sha256']))
        assert np.array_equal(z['index'],ids)
        return {k:z[k] for k in z.files if k!='index'}
    if ds=='a01':
        folder=R29/'evaluation'/d/ds
        name='scores_and_choices.npz'
        parts=[verified(folder/name,metadata(folder/'summary.json')['files'][name])]
    else:
        parts=[verified(p.parent/'scores.npz',metadata(p)['scores_sha256']) for p in sorted((R30/'evaluation'/ds/d).glob('part*/summary.json'))]
    data=[np.load(p) for p in parts]
    def join(k):return np.concatenate([a[k] for a in data])
    idx=join('index')
    order=np.argsort(idx)
    ix=order[np.searchsorted(idx[order],ids)]
    assert np.array_equal(idx[ix],ids) and np.array_equal(join('label')[ix],y)
    return {f'R29fixed_{s}':join(f'score_crossing_fixed_train_{s}')[ix] for s in SEEDS}
def load(ds,d):
    if ds==DA:
        r,_,h,folder,rec=dataset_inputs(d,DA)
        ids=np.flatnonzero([row['role']=='validation' for row in r])
        y=np.array([r[k]['label'] for k in ids])
        refs=development_baselines(d,r,ids,y)
        values={f'{m}_{s}':z for (m,s),z in refs.items() if m in [NATIVE,ALIGNED,OLD]}
        for row in metadata(verified(R29/'model_catalog.json',metadata(R29/'development_freeze.json')['catalog_sha256'])):
            if row['detector']!=d:continue
            ar=np.load(verified(R29/row['task']/'validation.npz',row['files']['validation.npz']))
            assert np.array_equal(ids,ar['index']) and np.array_equal(y,ar['label'])
            values[f"R29fixed_{row['seed']}"]=ar['score']
        return [r[k] for k in ids],ids,y,h[ids,0],values
    if ds=='a01':
        r,ids,_,receipt,folder,h=comparison_inputs(ds,d)
        verified(folder/'features.npy',receipt['features_sha256'])
        _,_,_,values=ref(ds,d,ids)
        h=h[:,0].copy()
        assert np.array_equal(ids,np.arange(len(r)))
    else:
        r=metadata(verified(OUT/'samples.json',metadata(OUT/'sample_lock.json')['sha256']))[ds]['rows']
        path=OUT/f'{ds}_{d}.npz'
        a=np.load(verified(path,metadata(path.with_suffix('.json'))['sha256']))
        ids=a['index'];h=a['h']
        assert len(ids)==len(r)
        values={k:a[k] for k in a.files if k not in ['h','index','z']}
        values.update({f'Q{q}_0':a['z'][:,j] for j,q in enumerate(Q) if j})
    y=np.array([row['label'] for row in r])
    if d in DETS:values.update(fixed(ds,d,ids,y))
    return r,ids,y,h,values
def apply_models(d,ds,ids,y,h,values,catalog):
    raw=np.load(verified(OUT/f'scaler_{d}.npz',metadata(OUT/f'scale_{d}.json')['sha256']))
    xx=h.copy()
    xx-=raw['mean']
    xx/=raw['scale']
    x=[torch.from_numpy(a.astype('float32',copy=False)) for a in (xx,scaler_for(d).transform(h))]
    for row in catalog:
        if row['detector']!=d:continue
        arm,seed=row['arm'],row['seed']
        folder=OUT/'tasks'/f'{d}_{arm}_{seed}'
        net=model(d,arm)
        net.load_state_dict(torch.load(verified(folder/'model.pt',row['model']),map_location='cpu',weights_only=True))
        net.eval()
        with torch.inference_mode():
            scores=np.concatenate([predict(net,t,coordinates(d))[0].numpy() for t in x[arm=='null'].split(512)])
        if ds==DA:
            saved=np.load(verified(folder/'validation.npz',row['validation']))
            assert np.array_equal(ids,saved['index']) and np.array_equal(y,saved['label'])
            np.testing.assert_allclose(scores,saved['score'],atol=1e-5,rtol=1e-5)
            scores=saved['score']
        values[f'{arm}_{seed}']=scores
def confidence(ds,d,r,y,zs):
    if ds==DA or d not in DETS:return []
    labels=np.unique(y)
    components=[v['component_id'] if ds=='a01' else Path(v['member']).stem for v in r]
    keys,ix=np.unique(components,return_inverse=True)
    names=[NATIVE,ALIGNED,OLD,*ARMS,'R29fixed','R29']
    trues=np.stack([np.mean([(zs[f'{m}_{s}']>0)==y for s in ([0] if m in (NATIVE,ALIGNED) else SEEDS)],axis=0) for m in names],axis=1)
    # Content cluster influence-function variance of seed-mean BACC differences.
    est=np.zeros(len(names));influence=np.zeros((len(keys),len(names)))
    for label in labels:
        mask=y==label
        mu=trues[mask].mean(0)
        est+=mu/2
        np.add.at(influence,ix[mask],(trues[mask]-mu)/(2*mask.sum()))
    out=[]
    for i in range(1,len(names)):
        for j in range(i):
            diff=est[i]-est[j]
            std=np.linalg.norm(influence[:,i]-influence[:,j])*np.sqrt(len(keys)/(len(keys)-1))
            out.append(dict(ds=ds,d=d,clusters=len(keys),method=names[i],ref=names[j],delta_BACC=diff,low=diff-1.96*std,high=diff+1.96*std))
    return out
def evaluate(ds,d,catalog):
    print('START',ds,d,flush=True)
    r,ids,y,h,zs=load(ds,d)
    if d in DETS:apply_models(d,ds,ids,y,h,zs,catalog)
    assert all(z.shape==y.shape and np.isfinite(z).all() for z in zs.values())
    np.savez(OUT/f'test_{ds}_{d}.npz',index=ids,label=y,**zs)
    gen=None if ds in [DA,'chameleon'] else np.array([v['generator'] for v in r])
    metrics=[];diff=[];lookup={}
    for key,z in zs.items():
        method,s=key.rsplit('_',1)
        scores=cells(y,z,gen)
        if ds=='aiginow':
            sub=np.array([v['subset'] for v in r])
            for t in np.unique(sub):
                ix=sub==t
                scores.update({t+'/'+k:a for k,a in cells(y[ix],z[ix],gen[ix]).items()})
        for g,ms in scores.items():
            row=dict(ds=ds,d=d,group=g,method=method,seed=int(s),**ms)
            metrics.append(row)
            lookup[method,int(s),g]=row
    for row in metrics:
        m,s,g=row['method'],row['seed'],row['group']
        for refname in [NATIVE,ALIGNED,OLD,*ARMS,'R29fixed']:
            if m==refname:continue
            if refname in ARMS+['R29fixed'] and m not in ['R29','R29fixed','null','mlp']:continue
            for rs in ([0] if refname in [NATIVE,ALIGNED] else ([s] if s else SEEDS)):
                if (refname,rs,g) not in lookup:continue
                refrow=lookup[refname,rs,g]
                assert row['N']==refrow['N']
                diff.append(dict(ds=ds,d=d,group=g,method=m,seed=s,ref=refname,ref_seed=rs,**{'delta_'+k:row[k]-refrow[k] if row[k] is not None else None for k in COUNTS+RATES}))
    print('DONE',ds,d,len(ids),flush=True)
    return metrics,diff,confidence(ds,d,r,y,zs)
def main():
    check('heads');check('pilot')
    torch.set_num_threads(2)
    history='historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(R21/history,metadata(R21/'completion.json')['files'][history]),OUT/history)
    while not (OUT/'freeze.json').exists():time.sleep(6)
    catalog=metadata(OUT/'freeze.json')['catalog']
    assert len(catalog)==18
    hist=[]
    for a in catalog:
        f=OUT/'tasks'/f"{a['detector']}_{a['arm']}_{a['seed']}"/'history.csv'
        t=pd.read_csv(verified(f,a['history']))
        assert len(t)==a['executed_epochs']
        hist.append(t)
        sel=t.iloc[a['selected_epoch']-1]
        for key in ('train_BACC','val_BACC','train_BCE','val_BCE'):a[key]=sel[key]
    pd.DataFrame(catalog).to_csv(OUT/'training.csv',index=False)
    pd.concat(hist).to_csv(OUT/'epochs.csv',index=False)
    metrics=[];paired=[];ci=[]
    for ds in (DA,*DS,'a01'):
        for d in (DISPLAY if ds in DS else DETS):
            if ds in DS:
                while not (OUT/f'{ds}_{d}.json').exists():time.sleep(4)
            if ds=='chameleon' and d in DETS:
                while not (OUT/f'fixed_{d}.json').exists():time.sleep(4)
            m,p,c=evaluate(ds,d,catalog)
            metrics.extend(m);paired.extend(p);ci.extend(c)
        for name,items,keys in [('metrics',metrics,['ds','d','group','method']),('diff',paired,['ds','d','group','method','ref'])]:
            frame=pd.DataFrame(items)
            frame.to_csv(OUT/f'{name}_per_seed.csv',index=False)
            means=frame.groupby(keys,as_index=False)[[k for k in frame.columns if k not in keys+['seed','ref_seed']]].mean()
            means.to_csv(OUT/f'{name}_mean.csv',index=False)
        if ci:pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    dump(OUT/'completed.json',dict(utc=utc(),tasks=len(catalog),rows=len(metrics),paired=len(paired),sha256={p.name:sha(p) for p in OUT.glob('*.csv')}))
if __name__=='__main__':main()
