import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT.parent
R00=RESULTS/'R00_learned_response_mlp_20261017'
R01=RESULTS/'R01_cross_detector_old_vs_learned_20261017'
A01=RESULTS/'A01_aigc_official_full_test_20261020'
F=ROOT/'frozen_E00'
CONFIG=json.loads((ROOT/'config.json').read_text())
DETECTORS=CONFIG['detectors']
VARIANTS=CONFIG['variants']
BASELINE='pre_x_concat'
FAMILIES=['SD2.1','SD3.5','FLUX.1']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)

def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str})
def source(det):return R00 if det=='dda' else R01/det

def data(det):
    ids=read(F/'development_ids.csv');folds=read(F/'group_folds.csv').set_index('base_id');early=read(F/'mlp_early_stop_groups.csv')
    folder=source(det);m=read(folder/'feature_manifest.csv');h=np.load(folder/'features.npy',mmap_mode='r')
    ix=m.pivot(index='id',columns='branch',values='feature_index').loc[ids.id,['x','J80','R21']].to_numpy(int)
    H=np.asarray(h[ix],dtype=np.float32)
    return ids,folds,early,H,folds.loc[ids.base_id,'outer_fold'].to_numpy(int)

def selected(H,variant):return H if '_no_x_' not in variant else H[:,1:,:]
def threshold(real):
    assert len(real)>0 and np.isfinite(real).all()
    t=float(np.sort(real)[len(real)-1-math.floor(.05*len(real))]);assert (real>t).sum()<=math.floor(.05*len(real));return t

def check_lock():
    for name,h in json.loads((ROOT/'protocol_lock.json').read_text())['sha256'].items():assert sha(ROOT/name)==h,name

def old_prediction_path(det,seed,of):
    if det=='dda':return R00/'tasks'/f'Full_response_seed{seed}_outer{of}'/'outer_predictions.csv'
    return R01/'tasks'/det/f'Learned_R_full_seed{seed}_outer{of}'/'outer_predictions.csv'
