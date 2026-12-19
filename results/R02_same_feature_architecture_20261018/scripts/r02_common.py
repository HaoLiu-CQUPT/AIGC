import json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'R01_cross_detector_old_vs_learned_20261017'
F=ROOT/'frozen_E00'
CONFIG=json.loads((ROOT/'config.json').read_text())
DETECTORS=['npr','univfd','rine4']
FAMILIES=['SD2.1','SD3.5','FLUX.1']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def dump(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str,'base_image_id':str})
def aucs(ids,s,index):
    a={}
    for g in FAMILIES:
        m=index&ids.group.isin(['Real',g]).to_numpy();a[g+'_AUC']=float(roc_auc_score(ids.label.to_numpy()[m],s[m]))
    a['macro_AUC']=float(np.mean(list(a.values())));a['worst_AUC']=min(a[g+'_AUC'] for g in FAMILIES)
    a['worst_group']=min(FAMILIES,key=lambda g:a[g+'_AUC']);return a
def threshold(real):
    assert len(real)>0 and np.isfinite(real).all()
    t=float(np.sort(real)[len(real)-1-math.floor(.05*len(real))]);assert (real>t).sum()<=math.floor(.05*len(real));return t
def wilson(k,n):
    z=1.959963984540054;den=1+z*z/n;c=(k/n+z*z/(2*n))/den;h=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return float(c-h),float(c+h)
def data(det):
    ids=read(F/'development_ids.csv');folds=read(F/'group_folds.csv').set_index('base_id');early=read(F/'mlp_early_stop_groups.csv')
    folder=SOURCE/det;m=read(folder/'feature_manifest.csv');h=np.load(folder/'features.npy',mmap_mode='r')
    ix=m.pivot(index='id',columns='branch',values='feature_index').loc[ids.id,CONFIG['branches']].to_numpy(int)
    H=np.asarray(h[ix],dtype=np.float32);outer=folds.loc[ids.base_id,'outer_fold'].to_numpy(int)
    return ids,folds,early,H,outer
def check_lock():
    lock=json.loads((ROOT/'protocol_lock.json').read_text())
    for name,h in lock['sha256'].items():assert sha(ROOT/name)==h,name
