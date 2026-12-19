import json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'R01_cross_detector_old_vs_learned_20261017'
R02=ROOT.parent/'R02_same_feature_architecture_20261018'
F=ROOT/'frozen_E00'
CONFIG=json.loads((ROOT/'config.json').read_text())
DETECTORS=CONFIG['detectors'];FAMILIES=CONFIG['targets']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str,'base_image_id':str},float_precision='round_trip')
def check_lock():
    lock=json.loads((ROOT/'protocol_lock.json').read_text())
    for name,h in lock['sha256'].items():assert sha(ROOT/name)==h,name
def threshold(real):
    assert len(real)>0 and np.isfinite(real).all()
    t=float(np.sort(real)[len(real)-1-math.floor(.05*len(real))]);assert (real>t).sum()<=math.floor(.05*len(real));return t
def wilson(k,n):
    z=1.959963984540054;den=1+z*z/n;c=(k/n+z*z/(2*n))/den;h=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return float(c-h),float(c+h)
def aucs(ids,s,mask,families):
    a={}
    for g in families:
        m=mask&ids.group.isin(['Real',g]).to_numpy();a[g+'_AUC']=float(roc_auc_score(ids.label.to_numpy()[m],s[m]))
    a['macro_AUC']=float(np.mean(list(a.values())));return a
def data(det):
    ids=read(F/'development_ids.csv');folds=read(F/'group_folds.csv').set_index('base_id');early=read(F/'mlp_early_stop_groups.csv')
    m=read(SOURCE/det/'feature_manifest.csv');h=np.load(SOURCE/det/'features.npy',mmap_mode='r')
    ix=m.pivot(index='id',columns='branch',values='feature_index').loc[ids.id,CONFIG['branches']].to_numpy(int)
    H=np.asarray(h[ix],dtype=np.float32);outer=folds.loc[ids.base_id,'outer_fold'].to_numpy(int)
    return ids,folds,early,H,outer
def split(ids,folds,early,outer,target,of):
    bases=ids.base_id.to_numpy();train=(outer!=of)&(ids.group.to_numpy()!=target);test=(outer==of)&ids.group.isin(['Real',target]).to_numpy()
    inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if outer[i]!=of else -1 for i,b in enumerate(bases)])
    assert set(bases[train]).isdisjoint(bases[test])
    parts=[]
    for inf in range(4):
        tr=train&(inn!=inf);va=train&(inn==inf);roles=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role
        es=tr&np.array([roles.get(b)=='early_stop' for b in bases]);ft=tr&np.array([roles.get(b)=='fit' for b in bases]);assert np.array_equal(ft|es,tr)
        masks={'fit':ft,'early_stop':es,'inner_val':va,'outer_test':test}
        for role,m in masks.items():
            expected={'Real',target} if role=='outer_test' else set(['Real']+[g for g in FAMILIES if g!=target])
            assert set(ids.loc[m,'group'])==expected,(target,of,inf,role)
            assert set(ids.loc[m,'label'])=={0,1}
        for a,ma in masks.items():
            for b,mb in masks.items():
                if a!=b:assert set(bases[ma]).isdisjoint(bases[mb]),(target,of,inf,a,b)
        assert not (ids.loc[train,'group']==target).any();parts.append((ft,es,tr,va))
    assert np.array_equal(np.sum([v.astype(int) for _,_,_,v in parts],axis=0),train.astype(int))
    return train,test,inn,parts
def taskdir(target,det,name,of,lr=False):return ROOT/('score_models' if lr else 'tasks')/target/det/f'{name}_outer{of}'
def score_features(det,H,ids):
    m=read(SOURCE/det/'feature_manifest.csv')
    z=m.pivot(index='id',columns='branch',values='logit').loc[ids.id,CONFIG['branches']].to_numpy(float)
    s=m.pivot(index='id',columns='branch',values='sigmoid').loc[ids.id,CONFIG['branches']].to_numpy(float);sx,sj,sr=s.T
    old=np.c_[sx,sj-sx,sr-sj,(sx-sj)/(sr-sj+1e-8),((sj<sx)&(sx<sr)).astype(int),np.minimum(sx-sj,sr-sx)]
    assert np.isfinite(old).all()
    return {'Hx_LR':H[:,0,:],'Old_Cfull_R_tuned':old,'B0_raw':z[:,0]}
