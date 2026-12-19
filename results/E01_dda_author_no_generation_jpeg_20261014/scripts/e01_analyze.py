import time,math
from collections import defaultdict
import numpy as np,sklearn,scipy,joblib
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *
t0=time.time();assert load(ROOT/'score_summary.json')['status']=='COMPLETE'
ids=read(FROZEN/'development_ids.csv');folds={r['base_id']:r for r in read(FROZEN/'group_folds.csv')};n=len(ids)
assert sha(FROZEN/'group_folds.csv')==load(ROOT/'config.json')['fold_sha256']
cache=read(ROOT/'shared_raw_logits.csv');full=read(ROOT/'full_image_B0_logits.csv')
lookup={(r['id'],r['branch']):r for r in cache+full};assert len(lookup)==n*5
y=np.array([int(m['label']) for m in ids]);groups=np.array([m['group'] for m in ids]);bases=np.array([m['base_id'] for m in ids]);outer=np.array([int(folds[b]['outer_fold']) for b in bases])
z=np.array([[float(lookup[(m['id'],b)]['logit']) for b in ['x','J80','R21','J80R21','x_full_B0']] for m in ids]);assert np.isfinite(z).all()
def feat(z):
 x,j,r,jr,full=z.T
 return {'B0_raw':x,'B0_LR':x[:,None],'BJ':np.column_stack([x,j-x]),'GJ':np.column_stack([x,j-x,jr-j]),'GR':np.column_stack([x,j-x,r-j]),'G4':np.column_stack([x,j-x,jr-j,r-jr]),'Full_B0_raw':full,'Full_B0_LR':full[:,None]}
features=feat(z)
s=np.array([[float(lookup[(m['id'],b)]['sigmoid']) for b in ['x','J80','R21','J80R21','x_full_B0']] for m in ids])
for name,a in feat(s).items():
 if not name.startswith('Full'):features['sigmoid_'+name]=a
raw_names=[name for name in features if name.endswith('_raw')]
def fit(X,index):
 model=make_pipeline(StandardScaler(),LogisticRegression(C=1,penalty='l2',class_weight='balanced',solver='liblinear',max_iter=5000,random_state=SEED))
 model.fit(X[index],y[index]);assert model[-1].n_iter_.max()<5000;return model
def threshold(real):
 assert len(real)>0 and np.isfinite(real).all()
 value=float(np.sort(real)[len(real)-1-int(math.floor(.05*len(real)))])
 assert sum(real>value)<=math.floor(.05*len(real));return value
def wilson(k,n):
 zz=1.959963984540054;den=1+zz*zz/n;center=(k/n+zz*zz/(2*n))/den;half=zz*np.sqrt((k/n)*(1-k/n)/n+zz*zz/(4*n*n))/den
 return [float(center-half),float(center+half)]
oof={name:np.full(n,np.nan) for name in features};pred={name:np.zeros(n,dtype=int) for name in features};thresholds=[];innerrows=[];predrows=[];foldmetrics=[]
modeldir=ROOT/'models';modeldir.mkdir(exist_ok=True)
families=['SD2.1','SD3.5','FLUX.1']
def aucs(scores,mask=None):
 if mask is None:mask=np.ones(n,dtype=bool)
 return {g:float(roc_auc_score(y[mask&((groups=='Real')|(groups==g))],scores[mask&((groups=='Real')|(groups==g))])) for g in families}
for name,X in features.items():
 print('ANALYZE',name,flush=True)
 for of in range(5):
  train=outer!=of;valid=~train;inscore=np.full(n,np.nan);inn=np.array([int(folds[b]['inner_fold_outer_'+str(of)]) if train[i] else -1 for i,b in enumerate(bases)])
  assert set(bases[train]).isdisjoint(bases[valid])
  for inf in range(4):
   tr=train&(inn!=inf);va=train&(inn==inf);assert set(bases[tr]).isdisjoint(bases[va])
   if name in raw_names:score=X[va]
   else:
    mod=fit(X,tr);score=mod.decision_function(X[va]);joblib.dump(mod,modeldir/f'{name}_outer{of}_inner{inf}.joblib')
   inscore[va]=score
   innerrows.extend({'method':name,'outer_fold':of,'inner_fold':inf,'id':ids[i]['id'],'base_id':bases[i],'label':int(y[i]),'group':groups[i],'score':float(inscore[i])} for i in np.flatnonzero(va))
  assert np.isfinite(inscore[train]).all()
  real=train&(y==0);th=threshold(inscore[real]);k=int(sum(inscore[real]>th));nr=int(real.sum())
  thresholds.append({'method':name,'outer_fold':of,'threshold':th,'rule':'score>threshold','target_FPR':.05,'source':'outer-training 4-inner-fold OOF Real only','real_count':nr,'source_FP_count':k,'source_FPR':k/nr,'source_FPR_wilson_low':wilson(k,nr)[0],'source_FPR_wilson_high':wilson(k,nr)[1],'fold_sha256':sha(FROZEN/'group_folds.csv')})
  if name in raw_names:vs=X[valid]
  else:
   mod=fit(X,train);vs=mod.decision_function(X[valid]);joblib.dump(mod,modeldir/f'{name}_outer{of}.joblib')
  oof[name][valid]=vs;pred[name][valid]=(vs>th).astype(int)
  for i in np.flatnonzero(valid):predrows.append({'id':ids[i]['id'],'base_id':bases[i],'group':groups[i],'label':int(y[i]),'outer_fold':of,'method':name,'score':float(oof[name][i]),'probability':float(expit(oof[name][i])) if name not in raw_names else (float(expit(oof[name][i])) if not name.startswith('sigmoid') else float(oof[name][i])),'threshold':th,'prediction':int(pred[name][i]),'correct':int(pred[name][i]==y[i]),'threshold_source':'training-side inner OOF Real'})
  fm=aucs(oof[name],valid);foldmetrics.append({'method':name,'outer_fold':of,**{g+'_AUC':v for g,v in fm.items()},'macro_AUC':np.mean(list(fm.values())),'Real_n':int(sum(valid&(y==0))),'FP':int(sum(pred[name][valid&(y==0)])),'recall':float(pred[name][valid&(y==1)].mean())})
 assert np.isfinite(oof[name]).all()
write(ROOT/'outer_predictions.csv',predrows);write(ROOT/'thresholds.csv',thresholds);write(ROOT/'inner_oof_predictions.csv',innerrows);write(ROOT/'fold_metrics.csv',foldmetrics)
metrics=[]
for name,scores in oof.items():
 aa=aucs(scores);k=int(sum(pred[name][y==0]));nr=int(sum(y==0));rec=float(pred[name][y==1].mean())
 metrics.append({'method':name,**{g+'_AUC':v for g,v in aa.items()},'macro_AUC':float(np.mean(list(aa.values()))),'worst_AUC':min(aa.values()),'worst_group':min(aa,key=aa.get),'fold_mean_macro_AUC':float(np.mean([r['macro_AUC'] for r in foldmetrics if r['method']==name])),'Real_n':nr,'FP':k,'FPR':k/nr,'FPR_wilson_low':wilson(k,nr)[0],'FPR_wilson_high':wilson(k,nr)[1],'fake_n':int(sum(y==1)),'TP':int(sum(pred[name][y==1])),'recall':rec,'balanced_accuracy':(.0+1-k/nr+rec)/2,**{g+'_recall':float(pred[name][groups==g].mean()) for g in families}})
write(ROOT/'metrics.csv',metrics)
pairs=[('GR','GJ'),('G4','GJ'),('GJ','BJ'),('GR','BJ'),('G4','BJ'),('BJ','B0_LR'),('GR','B0_LR'),('GJ','B0_LR'),('G4','B0_LR'),('B0_raw','Full_B0_raw'),('B0_LR','Full_B0_LR')]
# Fast weighted empirical AUC with ties, integer content bootstrap weights.
base_names=list(oof);ubase,bidx=np.unique(bases,return_inverse=True);precalc={}
for name,scores in oof.items():
 for g in families:
  ix=np.flatnonzero((groups=='Real')|(groups==g));ix=ix[np.argsort(scores[ix],kind='mergesort')];vals=scores[ix];ends=np.r_[np.flatnonzero(np.diff(vals))+1,len(vals)];starts=np.r_[0,ends[:-1]]
  precalc[(name,g)]=(ix,starts,y[ix])
def wa(name,g,w):
 ix,starts,labels=precalc[(name,g)];ww=w[ix];pos=np.add.reduceat(ww*labels,starts);neg=np.add.reduceat(ww*(1-labels),starts)
 return float(np.sum(pos*(np.cumsum(neg)-neg+neg*.5))/(pos.sum()*neg.sum()))
for name in oof:
 for g in families:
  assert abs(wa(name,g,np.ones(n))-aucs(oof[name])[g])<1e-12, 'weighted bootstrap AUC implementation mismatch'
rng=np.random.default_rng(SEED);boot={name:[] for name in oof}
for rep in range(2000):
 bw=np.bincount(rng.integers(0,len(ubase),len(ubase)),minlength=len(ubase));w=bw[bidx]
 for name in oof:
  a=[wa(name,g,w) for g in families];boot[name].append(a+[float(np.mean(a)),float(min(a))])
 if rep%400==0:print('BOOTSTRAP',rep,flush=True)
intervals=[];deltas=[];names=families+['macro','worst']
for name in oof:
 a=np.array(boot[name])
 for j,g in enumerate(names):
  lo,hi=np.percentile(a[:,j],[2.5,97.5]);intervals.append({'method':name,'metric':g+'_AUC','low':lo,'high':hi,'replicates':2000,'unit':'base_id','seed':SEED})
for candidate,ref in pairs:
 d=np.array(boot[candidate])-np.array(boot[ref]);ma=next(r for r in metrics if r['method']==candidate);mb=next(r for r in metrics if r['method']==ref)
 for j,g in enumerate(names):
  key=g+'_AUC';lo,hi=np.percentile(d[:,j],[2.5,97.5]);deltas.append({'candidate':candidate,'reference':ref,'metric':key,'delta':ma[key]-mb[key],'low':lo,'high':hi,'replicates':2000,'unit':'base_id','seed':SEED})
write(ROOT/'auc_intervals.csv',intervals);write(ROOT/'paired_delta_auc.csv',deltas)
transfers=[];transfer_ids=[]
for candidate,ref in pairs:
 for g in ['All','Real']+families:
  mask=np.ones(n,dtype=bool) if g=='All' else groups==g
  old=pred[ref]==y;new=pred[candidate]==y;corrected=mask&~old&new;introduced=mask&old&~new
  transfers.append({'candidate':candidate,'reference':ref,'group':g,'n':int(mask.sum()),'corrected_errors':int(corrected.sum()),'introduced_errors':int(introduced.sum()),'net_corrected':int(corrected.sum()-introduced.sum()),'both_wrong':int(sum(mask&~old&~new))})
  for i in np.flatnonzero(corrected|introduced):transfer_ids.append({'candidate':candidate,'reference':ref,'group':g,'id':ids[i]['id'],'base_id':bases[i],'change':'corrected' if corrected[i] else 'introduced'})
write(ROOT/'error_transfers.csv',transfers);write(ROOT/'error_transfer_ids.csv',transfer_ids)
final=[]
for name,X in features.items():
 th=threshold(oof[name][y==0])
 if name not in raw_names:
  mod=fit(X,np.ones(n,dtype=bool));joblib.dump(mod,modeldir/f'{name}_full_development.joblib')
  final.append({'method':name,'threshold':th,'threshold_source':'pooled development outer OOF Real; full refit scale may differ','model_file':str(modeldir/f'{name}_full_development.joblib'),'training_count':n,'coef':mod[-1].coef_.tolist(),'intercept':mod[-1].intercept_.tolist(),'scaler_mean':mod[0].mean_.tolist(),'scaler_scale':mod[0].scale_.tolist()})
 else:final.append({'method':name,'threshold':th,'threshold_source':'development Real raw; no fitted detector','training_count':0})
dump(ROOT/'final_models.json',final)
dump(ROOT/'analysis_summary.json',{'status':'COMPLETE','protocol':'E00-v1-aligned','images':n,'base_groups':len(ubase),'outer_folds':5,'inner_folds':4,'methods':base_names,'BJR_alias':'GJ, exactly identical definition and output','bootstrap_replicates':2000,'elapsed_seconds':time.time()-t0,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'metrics':metrics,'new_blind_test':False,'independent_calibration':False})
print('ANALYSIS_COMPLETE',time.time()-t0,flush=True)
