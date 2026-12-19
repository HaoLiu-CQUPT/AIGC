#!/usr/bin/env python3
"""Freeze all classifier choices from pilot only, before locked-set evaluation."""
import hashlib, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT=Path('/srv/aigc/DDA_data/eval/results/dual_reference_separability_20260923')
OLD=Path('/srv/aigc/DDA_data/eval/results/dual_reference_20260922')
SEED=20260923
RESP=['delta_jpeg','delta_vae_matched','relative_position','dual_order','min_margin']
SETS={
 'A_sx':['s_x'], 'B_response':RESP, 'C_full':['s_x']+RESP,
 'D3_scores':['s_x','s_jx','s_jrx'], 'D4_scores_rx':['s_x','s_jx','s_jrx','s_rx'],
 'abl_sx_djpeg':['s_x','delta_jpeg'], 'abl_sx_dvae':['s_x','delta_vae_matched'],
 'abl_sx_djpeg_dvae':['s_x','delta_jpeg','delta_vae_matched']
}
CS=[.01,.1,1.,10.,100.]

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()

def threshold_for(y,p):
 vals=np.unique(np.r_[0.,p,1.]); cand=(vals[:-1]+vals[1:])/2
 scores=np.array([balanced_accuracy_score(y,p>=t) for t in cand]); best=np.flatnonzero(scores==scores.max())
 # Deterministic tie break nearest 0.5.
 return float(cand[best[np.argmin(np.abs(cand[best]-.5))]]),float(scores.max())

def fit_frozen(df,features,name,ckpt,tag='main'):
 X=df[features].to_numpy(float); y=df.label.to_numpy(int); groups=df.base_image_id.to_numpy()
 cv=GroupKFold(n_splits=5,shuffle=True,random_state=SEED)
 c_scores={}
 for C in CS:
  fold=[]
  for tr,va in cv.split(X,y,groups):
   pipe=Pipeline([('scale',StandardScaler()),('lr',LogisticRegression(C=C,class_weight='balanced',penalty='l2',solver='liblinear',max_iter=5000,random_state=SEED))])
   pipe.fit(X[tr],y[tr]); fold.append(roc_auc_score(y[va],pipe.predict_proba(X[va])[:,1]))
  c_scores[str(C)]=[float(x) for x in fold]
 bestC=max(CS,key=lambda c:(np.mean(c_scores[str(c)]),-c))
 oof=np.empty(len(y));
 for tr,va in cv.split(X,y,groups):
  pipe=Pipeline([('scale',StandardScaler()),('lr',LogisticRegression(C=bestC,class_weight='balanced',penalty='l2',solver='liblinear',max_iter=5000,random_state=SEED))])
  pipe.fit(X[tr],y[tr]); oof[va]=pipe.predict_proba(X[va])[:,1]
 threshold,bacc=threshold_for(y,oof)
 final=Pipeline([('scale',StandardScaler()),('lr',LogisticRegression(C=bestC,class_weight='balanced',penalty='l2',solver='liblinear',max_iter=5000,random_state=SEED))]); final.fit(X,y)
 stem=f'{ckpt}__{tag}__{name}'; p=OUT/'models'/f'{stem}.joblib'; joblib.dump(final,p)
 lr=final.named_steps['lr']; sc=final.named_steps['scale']
 meta={'checkpoint':ckpt,'tag':tag,'name':name,'features':features,'C_grid':CS,'cv_fold_auc':c_scores,'selected_C':bestC,'oof_auc':float(roc_auc_score(y,oof)),'threshold':threshold,'oof_balanced_accuracy_at_threshold':bacc,'training_rows':len(df),'training_base_ids':int(df.base_image_id.nunique()),'training_groups':df.group.value_counts().to_dict(),'class_weight':'balanced','scaler_mean':sc.mean_.tolist(),'scaler_scale':sc.scale_.tolist(),'coefficients_standardized':lr.coef_[0].tolist(),'intercept':float(lr.intercept_[0]),'model_file':str(p)}
 j=OUT/'models'/f'{stem}.json'; j.write_text(json.dumps(meta,indent=2),encoding='utf-8'); meta['model_sha256']=sha(p); meta['metadata_sha256']=sha(j)
 return meta

def main():
 index=[]
 for ckpt in ('reproduced','author'):
  df=pd.read_csv(OUT/'features'/f'pilot_{ckpt}_group_clean.csv')
  for name,features in SETS.items(): index.append(fit_frozen(df,features,name,ckpt))
  # Existing 4:4:4 control is JPEG-only because the earlier control did not reconstruct VAE+JPEG 4:4:4.
  cp=OLD/'pilot'/f'jpeg_q80_444_control_{ckpt}.csv'
  if cp.exists():
   c=pd.read_csv(cp)[['id','score_444']].rename(columns={'score_444':'s_jx_444'})
   d=df.merge(c,on='id',validate='one_to_one'); d['delta_jpeg_444']=d.s_jx_444-d.s_x
   index.append(fit_frozen(d,['s_x','delta_jpeg_444'],'control_sx_djpeg444',ckpt,'control444'))
  for held in ('SD2.1','SD3.5','FLUX.1'):
   train=df[df.group!=held].copy()
   for name in ('A_sx','C_full'): index.append(fit_frozen(train,SETS[name],name,ckpt,f'loo_{held}'))
 (OUT/'models'/'index.json').write_text(json.dumps(index,indent=2),encoding='utf-8')
 lp=json.loads((OUT/'locked_test_protocol.json').read_text(encoding='utf-8'))
 lp['models_frozen_before_locked_inference']=True; lp['frozen_model_index_sha256']=sha(OUT/'models'/'index.json'); lp['frozen_models']=[{'checkpoint':m['checkpoint'],'tag':m['tag'],'name':m['name'],'features':m['features'],'selected_C':m['selected_C'],'threshold':m['threshold'],'model_sha256':m['model_sha256']} for m in index]
 (OUT/'locked_test_protocol.json').write_text(json.dumps(lp,indent=2),encoding='utf-8')
 print('FROZEN_MODELS',len(index)); print(json.dumps([{'checkpoint':x['checkpoint'],'tag':x['tag'],'name':x['name'],'C':x['selected_C'],'threshold':x['threshold'],'oof_auc':x['oof_auc']} for x in index],indent=2))
if __name__=='__main__': main()
