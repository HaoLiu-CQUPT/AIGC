from j03_model import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import joblib,warnings
from sklearn.exceptions import ConvergenceWarning

def main():
 checklock();det=sys.argv[1];start=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 rr=rows(ROOT/'data_manifest.jsonl');valid=np.load(ROOT/'common_valid.npy');roles=np.array([r['role'] for r in rr]);y=np.array([r['label'] for r in rr]);groups=np.array([r['content_group'] for r in rr])
 z=np.load(ROOT/'logits'/det/'logits.npy').astype(float);full=np.load(ROOT/'logits'/det/'full.npy').astype(float)
 va=np.flatnonzero(valid&(roles=='validation'));cal=np.flatnonzero(valid&(roles=='calibration'))
 results=[];dev=[]
 for size,name,seed in specs():
  tr=np.flatnonzero(valid&(roles=='train')&(np.array([r['small_train'] for r in rr]) if size==1320 else True));assert len(tr)==size
  out=taskpath(det,size,name,seed);out.mkdir(parents=True,exist_ok=True)
  if (out/'result.json').exists():results.append(json.loads((out/'result.json').read_text()));continue
  before=time.time();x=feature(z,name);sc=StandardScaler().fit(x[tr]);xx=sc.transform(x).astype(np.float32);joblib.dump(sc,out/'scaler.joblib')
  weights=len(tr)/(2*np.bincount(y[tr],minlength=2));meta=dict(detector=det,size=size,method=name,seed=seed,train_images=len(tr),train_groups=len(set(groups[tr])),validation_images=len(va),validation_groups=len(set(groups[va])),calibration_images=len(cal),calibration_groups=len(set(groups[cal])),train_labels=np.bincount(y[tr],minlength=2).tolist(),class_weights=weights.tolist(),standardization='per coordinate fit-only mean/std; no JPEG shape formulas for raw6',scaler_sha256=sha(out/'scaler.joblib'),manifest_sha256=sha(ROOT/'data_manifest.jsonl'),input_dimension=x.shape[1],code_lock_sha256=sha(ROOT/'code_lock.json'),frozen_detector_parameters=True)
  if name.startswith('MLP'):
   torch.manual_seed(seed);rng=np.random.default_rng(seed);net=MLP(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
   xt=torch.tensor(xx);yt=torch.tensor(y,dtype=torch.float32);wt=torch.tensor(weights,dtype=torch.float32)
   meta.update(parameters=sum(p.numel() for p in net.parameters()),architecture=f'{x.shape[1]}-32-16-1 GELU dropout0.1',loss='mean(w_y * BCEWithLogits); class weights N/(2*N_c); no auxiliary loss',optimizer='AdamW',learning_rate=CFG['learning_rate'],scheduler=None,weight_decay=CFG['weight_decay'],batch_size=CFG['batch_size'],max_epochs=CFG['max_epochs'],patience=CFG['patience'],min_delta=CFG['min_delta'],selection=CFG['selection'],training_mode='hidden layers and output jointly optimized; detector not loaded into training graph')
   dump(out/'training_config.json',meta)
   def predict(ix):
    net.eval()
    with torch.inference_mode():return torch.cat([net(xt[ix[b:b+4096]]) for b in range(0,len(ix),4096)]).numpy()
   def loss_eval(ix,s):
    ll=torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(s),yt[ix],reduction='none');w=wt[yt[ix].long()];return float((ll*w).sum()/w.sum())
   best=float('inf');best_epoch=0;bad=0;steps=0;hist=[]
   for epoch in range(1,CFG['max_epochs']+1):
    tick=time.time();net.train();perm=rng.permutation(tr);batch_total=0.
    for b in range(0,len(perm),CFG['batch_size']):
     ix=perm[b:b+CFG['batch_size']];opt.zero_grad(set_to_none=True);s=net(xt[ix]);loss=(torch.nn.functional.binary_cross_entropy_with_logits(s,yt[ix],reduction='none')*wt[yt[ix].long()]).mean()
     assert torch.isfinite(loss);loss.backward();opt.step();steps+=1;batch_total+=float(loss)*len(ix)
    ts=predict(tr);vs=predict(va);tl=loss_eval(tr,ts);vl=loss_eval(va,vs)
    if vl<best-CFG['min_delta']:
     best=vl;best_epoch=epoch;bad=0;torch.save(dict(state=net.state_dict(),epoch=epoch,meta=meta),out/'best.pt')
    else:bad+=1
    rec=dict(epoch=epoch,train_batch_BCE=batch_total/len(tr),train_BCE=tl,validation_BCE=vl,learning_rate=CFG['learning_rate'],optimizer_steps=steps,images_seen=epoch*len(tr),seconds=time.time()-before,epoch_seconds=time.time()-tick,best_epoch=best_epoch,bad_epochs=bad,**{'train_'+k:v for k,v in metric(y[tr],ts).items()},**{'validation_'+k:v for k,v in metric(y[va],vs).items()})
    hist.append(rec);writecsv(out/'history.csv',hist)
    dump(ROOT/f'training_progress_{det}.json',dict(size=size,method=name,seed=seed,epoch=epoch,best_epoch=best_epoch,train_BCE=tl,validation_BCE=vl,steps=steps,elapsed=time.time()-start))
    if epoch==1 or epoch%20==0:print('TRAIN',det,size,name,seed,epoch,'best',best_epoch,'loss',round(tl,5),round(vl,5),flush=True)
    if bad>=CFG['patience']:break
   checkpoint=torch.load(out/'best.pt',map_location='cpu');net.load_state_dict(checkpoint['state']);net.eval();score=predict(np.arange(len(y)))
   # Check saved scaler/model replay on held-out development rows.
   other=MLP(x.shape[1]);other.load_state_dict(torch.load(out/'best.pt',map_location='cpu')['state']);other.eval();probe=va[:32];xin=joblib.load(out/'scaler.joblib').transform(x[probe]).astype(np.float32)
   with torch.inference_mode():replay=other(torch.tensor(xin)).numpy()
   delta=float(np.max(np.abs(replay-score[probe])));assert delta<1e-5
   meta.update(actual_epochs=epoch,selected_epoch=best_epoch,early_stopped=bad>=CFG['patience'],stop_reason='validation patience' if bad>=CFG['patience'] else 'max_epochs',optimizer_steps=steps,images_seen=epoch*len(tr),best_validation_BCE=best,reload_max_abs_difference=delta,model_sha256=sha(out/'best.pt'))
  else:
   net=LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=2000,tol=1e-8,random_state=seed)
   with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always');net.fit(xx[tr],y[tr])
   assert not any(isinstance(w.message,ConvergenceWarning) for w in ws)
   score=net.decision_function(xx);joblib.dump(net,out/'model.joblib')
   meta.update(parameters=x.shape[1]+1,loss='class-balanced binary logloss + L2 with sklearn C=1',optimizer='L-BFGS',learning_rate='line search',scheduler=None,weight_decay='L2 C=1',batch_size='full batch',max_iterations=2000,actual_iterations=int(net.n_iter_[0]),max_epochs=None,actual_epochs=None,selected_epoch=None,early_stopped=False,selection='fixed configuration; numerical convergence',model_sha256=sha(out/'model.joblib'))
  t=threshold(score[cal][y[cal]==0]);meta.update(status='COMPLETE',seconds=time.time()-before,threshold=t,threshold_source='same held-out DDA calibration real2500; empiricalFPR<=5%; strict >',calibration_real_N=int((y[cal]==0).sum()),calibration_FP=int((score[cal][y[cal]==0]>t).sum()))
  for role,ix in [('train',tr),('validation',va),('calibration',cal)]:
   p=1/(1+np.exp(-np.clip(score[ix],-700,700)))
   for op,tt in [('fixed_probability_0.5',0.),('dev_fpr5',t)]:
    dev.append(dict(detector=det,size=size,method=name,seed=seed,role=role,operating_point=op,threshold=tt,balanced_BCE=float(log_loss(y[ix],p,sample_weight=weights[y[ix]],labels=[0,1])),**metric(y[ix],score[ix],tt)))
  dump(out/'result.json',meta);np.savez_compressed(out/'calibration_predictions.npz',index=cal,label=y[cal],score=score[cal]);results.append(meta)
  print('TRAIN_COMPLETE',det,size,name,seed,meta.get('actual_epochs'),meta.get('selected_epoch'),round(meta['seconds'],2),flush=True)
 native=[]
 for name,s in [('native_full',full),('native_aligned',z[:,0])]:
  t=threshold(s[cal][y[cal]==0]);native.append(dict(method=name,threshold=t,calibration_real_N=int((y[cal]==0).sum()),calibration_FP=int((s[cal][y[cal]==0]>t).sum()),threshold_source='same held-out DDA calibration real; strict >'))
 dump(ROOT/f'native_calibration_{det}.json',native);writecsv(ROOT/f'development_metrics_{det}.csv',dev);writecsv(ROOT/f'training_details_{det}.csv',results);dump(ROOT/f'training_summary_{det}.json',dict(status='COMPLETE',tasks=len(results),seconds=time.time()-start,results=results))
if __name__=='__main__':main()
