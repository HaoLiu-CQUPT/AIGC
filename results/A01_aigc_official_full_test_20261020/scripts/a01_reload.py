"""Remote replay of every actual outer model plus all new DDA fits."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import time,re
import joblib
from sklearn.preprocessing import StandardScaler
from a01_models import *

def neural(p,kind,H,ids,folds,early,outer,of,source):
 ck=torch.load(p,map_location='cpu');scaler=joblib.load(p.with_suffix('.scaler.joblib'))
 net=ResponseModel(H.shape[-1],kind);net.load_state_dict(ck['state_dict'],strict=True);net.eval()
 artifact=p.with_suffix('.activations.npz') if kind=='D_R' else p.with_suffix('.responses.npz')
 a=np.load(artifact,allow_pickle=False)
 assert np.array_equal(a['id'],ids.id.to_numpy(str))
 assert np.array_equal(a['base_id'],ids.base_id.to_numpy(str))
 assert a['model_sha256'].item()==sha(p) and a['scaler_sha256'].item()==sha(p.with_suffix('.scaler.joblib'))
 assert a['feature_manifest_sha256'].item()==sha(source/'feature_manifest.csv')
 tr=outer!=of
 if p.stem!='outer_model':
  inf=int(re.match(r'inner(\d+)',p.stem)[1])
  inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if tr[i] else -1 for i,b in enumerate(ids.base_id)])
  tr=tr&(inn!=inf)
  if p.stem.endswith('probe'):
   es=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role
   tr=tr&np.array([es.get(b)=='fit' for b in ids.base_id])
 assert np.array_equal(tr,np.isin(a['role'],['train','fit']))
 expected=StandardScaler().fit(H[tr].reshape(-1,H.shape[-1]))
 assert np.array_equal(scaler.mean_,expected.mean_) and np.array_equal(scaler.scale_,expected.scale_)
 x=torch.from_numpy(scaler.transform(H.reshape(-1,H.shape[-1])).reshape(H.shape).astype(np.float32))
 with torch.no_grad():s,r=net(x);s=s.numpy().astype(float);r=r.numpy()
 assert np.array_equal(s,a['score']),('score replay mismatch',str(p),np.max(abs(s-a['score'])))
 assert np.array_equal(r,a['r']),('activation replay mismatch',str(p))
 return {'model':str(p),'scaler_sha256':sha(p.with_suffix('.scaler.joblib')),'model_sha256':sha(p),'score_max_abs_difference':0.,'activation_max_abs_difference':0.,'training_only_scaler_exact':True,'binary_scores_bitwise_equal':True}

def linear(p,H,ids,outer,of):
 m=joblib.load(p);artifact=Path(str(p)+'.predictions.npz');a=np.load(artifact,allow_pickle=False)
 assert np.array_equal(a['id'],ids.id.to_numpy(str)) and a['model_sha256'].item()==sha(p)
 X=H[:,0,:];expected=StandardScaler().fit(X[a['train_mask']])
 assert np.array_equal(expected.mean_,m['scaler'].mean_) and np.array_equal(expected.scale_,m['scaler'].scale_)
 s=m.decision_function(X);assert np.array_equal(s,a['score'])
 if p.stem=='outer_model':assert np.array_equal(a['train_mask'],outer!=of)
 return {'model':str(p),'model_sha256':sha(p),'score_max_abs_difference':0.,'training_only_scaler_exact':True,'binary_scores_bitwise_equal':True}

def main():
 t=time.time();assert (DEV/'LR_summary.json').exists()
 catalog=catalogue();rows=[];newchecks=[];thchecks=[]
 for det in ['dda','npr','univfd','rine4']:
  ids,folds,early,H,outer,source=dev_data(det)
  assert len(ids)==2257 and ids.base_id.nunique()==2010
  for row in [r for r in catalog if r['detector']==det]:
   p=Path(row['model']);kind=row['method'];of=row['outer_fold']
   if kind=='Hx_LR':z=linear(p,H,ids,outer,of)
   else:z=neural(p,kind,H[:,SLOTS[kind]],ids,folds,early,outer,of,source)
   rows.append({**row,**z})
   inner=read(row['threshold_source']);tr=outer!=of
   assert not inner.id.duplicated().any() and set(inner.id)==set(ids.id[tr])
   assert np.array_equal(folds.loc[inner.base_id,'inner_fold_outer_'+str(of)].to_numpy(int),inner.inner_fold.to_numpy(int))
   th=threshold(inner.loc[inner.label==0,'score'].to_numpy())
   assert abs(th-row['threshold'])<=1e-12
   assert set(inner.base_id).isdisjoint(set(ids.base_id[~tr]))
   thchecks.append({'detector':det,'method':kind,'seed':row['seed'],'outer_fold':of,'threshold':row['threshold'],'recovered_from_own_inner_OOF':th,'max_abs_difference':abs(th-row['threshold']),'calibration_real_count':int((inner.label==0).sum()),'source':row['threshold_source'],'sha256':row['threshold_source_sha256']})
  print('OUTER_RELOAD_COMPLETE',det,len(rows),flush=True)
 # Every new DDA probe, inner, outer and all LR C candidates are replayed.
 ids,folds,early,H,outer,source=dev_data('dda')
 for p in sorted((DEV/'tasks/dda').rglob('*.pt')):
  of=int(p.parent.name[-1]);z=neural(p,'D_R',H,ids,folds,early,outer,of,source);newchecks.append(z)
 for p in sorted((DEV/'score_models/dda').rglob('*.joblib')):
  of=int(p.parent.name[-1]);z=linear(p,H,ids,outer,of);newchecks.append(z)
 assert len(newchecks)==240
 pd.DataFrame(catalog).to_csv(ROOT/'model_catalog.csv',index=False)
 pd.DataFrame(rows).to_csv(ROOT/'outer_reload_validation.csv',index=False)
 pd.DataFrame(newchecks).to_csv(ROOT/'dda_all_fit_reload_validation.csv',index=False)
 pd.DataFrame(thchecks).to_csv(ROOT/'threshold_validation.csv',index=False)
 # B0 threshold recovery uses the original development-side records.
 b0=[]
 for det in ['dda','npr','univfd','rine4']:
  folder=R00.parent/'E01_dda_author_no_generation_jpeg_20261014' if det=='dda' else R01
  table=read(folder/'thresholds.csv')
  table=table[table.method=='B0_raw']
  if det!='dda':table=table[table.detector==det]
  for row in table.to_dict('records'):
   of=int(row['outer_fold']);ids,folds,early,H,outer,source=dev_data(det)
   fm=read(source/'feature_manifest.csv');raw=fm[fm.branch=='x'].set_index('id').loc[ids.id]
   column='logit' # DDA retains original E01 raw in this column; extracted_logit has batch-rounding differences.
   th=threshold(raw.loc[(outer!=of)&(ids.label.to_numpy()==0),column].to_numpy())
   assert abs(th-row['threshold'])<=1e-12
   b0.append({'detector':det,'method':'B0_raw_aligned','outer_fold':of,'threshold':row['threshold'],'source':str(folder/'thresholds.csv'),'source_sha256':sha(folder/'thresholds.csv'),'verified_from_outer_training_real':True})
 assert len(b0)==20;pd.DataFrame(b0).to_csv(ROOT/'b0_threshold_catalog.csv',index=False)
 dump(ROOT/'model_freeze.json',{'status':'PASSED','outer_models':320,'new_DDA_all_fit_models':240,
  'model_catalog_sha256':sha(ROOT/'model_catalog.csv'),'threshold_validation_sha256':sha(ROOT/'threshold_validation.csv'),
  'all_binary_predictions_exact':True,'text_threshold_atol':1e-12,'text_threshold_rtol':0,
  'test_performance_computed':False,'seconds':time.time()-t})
 print('ALL_MODEL_RELOAD_AND_THRESHOLD_FREEZE_COMPLETE',time.time()-t,flush=True)

if __name__=='__main__':main()
