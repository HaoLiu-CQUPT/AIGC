"""Fixed historical architecture and keyed DEV features, without running old scripts."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import hashlib,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
R00=ROOT.parent/'R00_learned_response_mlp_20261017'
R01=ROOT.parent/'R01_cross_detector_old_vs_learned_20261017'
R02=ROOT.parent/'R02_same_feature_architecture_20261018'
DEV=ROOT.parent/'A01_aigc_official_full_test_20261019'/'dda_dev'
SEEDS=[20261014,20261015,20261016]
SLOTS={'S_X':[0,0,0],'S_J':[0,1,0],'S_V':[0,0,2],'S_R':[0,1,2],'D_R':[0,1,2]}
torch.set_num_threads(1)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str},float_precision='round_trip')
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def threshold(real):return float(np.sort(real)[len(real)-1-math.floor(.05*len(real))])

class ResponseExtractor(torch.nn.Module):
 def __init__(self,d):
  super().__init__();self.P=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU());self.E_J=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU());self.E_R=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU())
 def forward(self,h):
  e=self.P(h);return torch.cat([self.E_J(torch.cat([e[:,0],e[:,1]],1)),self.E_R(torch.cat([e[:,0],e[:,2]],1))],1)

class ResponseModel(torch.nn.Module):
 def __init__(self,d,kind):
  super().__init__();self.kind=kind
  if kind=='D_R':
   self.P=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU());self.concat_mlp=torch.nn.Sequential(torch.nn.Linear(96,27),torch.nn.ReLU(),torch.nn.Linear(27,1))
  else:
   self.response_extractor=ResponseExtractor(d);self.fusion_mlp=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
 def forward(self,h):
  if self.kind=='D_R':
   r=self.P(h).reshape(len(h),96);return self.concat_mlp(r).flatten(),r
  r=self.response_extractor(h);return self.fusion_mlp(r).flatten(),r

def dev_data(det):
 source=R00 if det=='dda' else R01/det
 ids=read(R00/'frozen_E00/development_ids.csv')
 folds=read(R00/'frozen_E00/group_folds.csv').set_index('base_id')
 early=read(R00/'frozen_E00/mlp_early_stop_groups.csv')
 fm=read(source/'feature_manifest.csv');a=np.load(source/'features.npy',mmap_mode='r')
 ix=fm.pivot(index='id',columns='branch',values='feature_index').loc[ids.id,['x','J80','R21']].to_numpy(int)
 H=np.asarray(a[ix],dtype=np.float32)
 outer=folds.loc[ids.base_id,'outer_fold'].to_numpy(int)
 return ids,folds,early,H,outer,source

def catalogue():
 aliases0={'S_X':'X_control','S_J':'JPEG_only','S_V':'VAE_only','S_R':'Full_response'}
 aliases1={'S_X':'Learned_X_control','S_J':'Learned_JPEG_only','S_V':'Learned_VAE_only','S_R':'Learned_R_full'}
 rows=[]
 for det in ['dda','npr','univfd','rine4']:
  for method in ['S_X','S_J','S_V','S_R','D_R','Hx_LR']:
   for seed in ([20261014] if method=='Hx_LR' else SEEDS):
    for of in range(5):
     if method.startswith('S_'):
      origin=R00 if det=='dda' else R01
      alias=(aliases0 if det=='dda' else aliases1)[method]
      folder=origin/'tasks'
      if det!='dda':folder/=det
      folder/=f'{alias}_seed{seed}_outer{of}'
     else:
      origin=DEV if det=='dda' else R02
      folder=origin/('score_models' if method=='Hx_LR' else 'tasks')/det
      folder/=f'Hx_LR_outer{of}' if method=='Hx_LR' else f'D_R_seed{seed}_outer{of}'
     p=folder/('outer_model.joblib' if method=='Hx_LR' else 'outer_model.pt')
     scaler=p if method=='Hx_LR' else folder/'outer_model.scaler.joblib'
     result=json.loads((folder/'result.json').read_text())
     rows.append({'detector':det,'method':method,'seed':seed,'outer_fold':of,'model':str(p),'scaler':str(scaler),
      'model_sha256':sha(p),'scaler_sha256':sha(scaler),'threshold':result['threshold'],
      'threshold_source':str(folder/'inner_oof_predictions.csv.gz'),
      'threshold_source_sha256':sha(folder/'inner_oof_predictions.csv.gz'),
      'score_definition':result['score_definition'],'origin':str(origin),'role':'outer_refit'})
 assert len(rows)==320
 return rows
