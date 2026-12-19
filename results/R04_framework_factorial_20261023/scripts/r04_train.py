from r04_common import *
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,platform,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch,joblib
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
from r04_model import ResponseModel
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
_CACHE={}

def fit(H,y,tr,seed,epochs,path,ids,variant,stop=None):
    start=time.time();d=H.shape[-1]
    assert stop is None or not (tr&stop).any()
    scaler=StandardScaler().fit(H[tr].reshape(-1,d))
    xx=torch.from_numpy(scaler.transform(H.reshape(-1,d)).reshape(H.shape).astype(np.float32));yy=torch.tensor(y,dtype=torch.float32)
    weights=torch.tensor(len(y[tr])/(2*np.bincount(y[tr],minlength=2)),dtype=torch.float32)
    torch.manual_seed(seed);model=ResponseModel(d,variant)
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    rng=np.random.default_rng(seed);idx=np.flatnonzero(tr);best=float('inf');bestepoch=0;bad=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();perm=rng.permutation(idx);loss_sum=0
        for begin in range(0,len(idx),CONFIG['batch_size']):
            batch=perm[begin:begin+CONFIG['batch_size']];opt.zero_grad(set_to_none=True)
            scores,_=model(xx[batch]);loss=(torch.nn.functional.binary_cross_entropy_with_logits(scores,yy[batch],reduction='none')*weights[y[batch]]).mean()
            assert torch.isfinite(loss);loss.backward();opt.step();loss_sum+=float(loss)*len(batch)
        model.eval();val=None
        if stop is not None:
            with torch.no_grad():
                si=np.flatnonzero(stop);s,_=model(xx[si]);losses=torch.nn.functional.binary_cross_entropy_with_logits(s,yy[si],reduction='none')
                val=float((losses*weights[y[si]]).sum()/weights[y[si]].sum())
            if val<best:best=val;bestepoch=epoch;bad=0;beststate={k:v.clone() for k,v in model.state_dict().items()}
            else:bad+=1
        history.append({'epoch':epoch,'train_BCE':loss_sum/len(idx),'early_stop_BCE':val})
        if stop is not None and bad>=CONFIG['patience']:break
    if stop is not None:model.load_state_dict(beststate)
    meta={'seed':seed,'variant':variant,'dimension':d,'parameter_count':sum(p.numel() for p in model.parameters()),'fusion_parameter_count':sum(p.numel() for p in model.fusion_mlp.parameters()),'epochs_executed':epoch,'selected_epoch':bestepoch if stop is not None else epochs,'best_stop_BCE':best if stop is not None else None,'train_images':int(tr.sum()),'train_base_groups':int(ids.loc[tr,'base_id'].nunique()),'scaler_fit_branch_rows':int(tr.sum()*H.shape[1]),'class_weights':weights.tolist(),'seconds':time.time()-start,'config_sha256':sha(ROOT/'config.json')}
    dump(str(path)+'.json',meta);pd.DataFrame(history).to_csv(str(path)+'.history.csv',index=False)
    if stop is not None:return None,meta
    with torch.no_grad():scores,r=model(xx);scores=scores.numpy().astype(float);r=r.numpy()
    assert np.isfinite(scores).all() and np.isfinite(r).all()
    joblib.dump(scaler,str(path)+'.scaler.joblib');torch.save({'state_dict':model.state_dict(),'meta':meta},str(path)+'.pt')
    if path.name=='outer_model':
        # Independent reconstruction from disk must reproduce every saved logit exactly.
        reload=ResponseModel(d,variant);reload.load_state_dict(torch.load(str(path)+'.pt',map_location='cpu',weights_only=False)['state_dict']);reload.eval()
        re_sc=joblib.load(str(path)+'.scaler.joblib');re_x=torch.from_numpy(re_sc.transform(H.reshape(-1,d)).reshape(H.shape).astype(np.float32))
        with torch.no_grad():re_s,_=reload(re_x)
        assert np.array_equal(re_s.numpy().astype(float),scores)
        np.savez_compressed(str(path)+'.responses.npz',id=ids.id.to_numpy(str),base_id=ids.base_id.to_numpy(str),role=np.where(tr,'train','held_out'),r=r,score=scores)
        dump(path.parent/'reload_validation.json',{'status':'PASSED','all_rows_bitwise_equal':True,'rows':len(ids),'model_sha256':sha(str(path)+'.pt'),'scaler_sha256':sha(str(path)+'.scaler.joblib')})
    return scores,meta

def task(spec):
    det,variant,seed,of=spec;started=time.time();out=ROOT/'tasks'/det/f'{variant}_seed{seed}_outer{of}';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    if det not in _CACHE:_CACHE[det]=data(det)
    ids,folds,early,H,outer=_CACHE[det];H=selected(H,variant);y=ids.label.to_numpy(int);bases=ids.base_id.to_numpy();tr_outer=outer!=of;valid=~tr_outer
    assert set(bases[tr_outer]).isdisjoint(bases[valid])
    inn=np.array([int(folds.loc[b,f'inner_fold_outer_{of}']) if tr_outer[i] else -1 for i,b in enumerate(bases)])
    inscore=np.full(len(ids),np.nan);epochs=[];pred=[];details=[]
    for inf in range(4):
        tr=tr_outer&(inn!=inf);va=tr_outer&(inn==inf)
        roles=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role
        assert set(roles.index)==set(bases[tr]);es=tr&np.array([roles.get(b)=='early_stop' for b in bases]);ft=tr&~es
        assert set(bases[ft]).isdisjoint(bases[es]) and set(bases[tr]).isdisjoint(bases[va])
        _,probe=fit(H,y,ft,seed,CONFIG['max_epochs'],out/f'inner{inf}_probe',ids,variant,stop=es)
        ep=probe['selected_epoch'];epochs.append(ep);details.append({'phase':'probe','inner_fold':inf,**probe})
        s,meta=fit(H,y,tr,seed,ep,out/f'inner{inf}_model',ids,variant);inscore[va]=s[va];details.append({'phase':'inner_refit','inner_fold':inf,**meta})
        p=ids.loc[va,['id','base_id','group','label']].copy();p['inner_fold']=inf;p['score']=s[va];pred.append(p)
    assert np.isfinite(inscore[tr_outer]).all();th=threshold(inscore[tr_outer&(y==0)]);ep=int(math.floor(np.median(epochs)+.5))
    s,meta=fit(H,y,tr_outer,seed,ep,out/'outer_model',ids,variant);details.append({'phase':'outer_refit',**meta})
    p=ids.loc[valid,['id','base_id','group','label']].copy();p['detector']=det;p['variant']=variant;p['seed']=seed;p['outer_fold']=of;p['score']=s[valid];p['probability']=expit(s[valid]);p['threshold']=th;p['prediction']=(p.score>th).astype(int);p['prediction_default']=(p.score>0).astype(int)
    p.to_csv(out/'outer_predictions.csv',index=False);pd.concat(pred,ignore_index=True).to_csv(out/'inner_oof_predictions.csv.gz',index=False);dump(out/'fit_details.json',details)
    replay=None
    if variant==BASELINE:
        old=read(old_prediction_path(det,seed,of)).set_index('id').loc[p.id]
        replay={'max_abs_score_difference':float(np.max(np.abs(old.score.to_numpy()-p.score.to_numpy()))),'threshold_difference':float(abs(old.threshold.iloc[0]-th)),'prediction_equal':bool(np.array_equal(old.prediction.to_numpy(),p.prediction.to_numpy()))}
        assert replay['max_abs_score_difference']<1e-6 and replay['threshold_difference']<1e-6 and replay['prediction_equal'],(det,seed,of,replay)
    result={'detector':det,'variant':variant,'seed':seed,'outer_fold':of,'epoch':ep,'inner_epochs':epochs,'threshold':th,'threshold_source':'four inner OOF Real from outer training only; strict >; target 5% FPR','calibration_real_n':int((tr_outer&(y==0)).sum()),'calibration_FP':int((inscore[tr_outer&(y==0)]>th).sum()),'parameter_count':meta['parameter_count'],'baseline_replay':replay,'seconds':time.time()-started}
    dump(out/'result.json',result);print('TASK_COMPLETE',det,variant,seed,of,round(time.time()-started,1),flush=True);return result

def verify():
    check_lock();dependencies=[]
    for det in DETECTORS:
        folder=source(det);ex=json.loads((folder/'extraction_summary.json').read_text())
        assert ex['status']=='COMPLETE' and ex['all_logit_comparisons_passed']
        for name,key in [('features.npy','features_sha256'),('feature_manifest.csv','feature_manifest_sha256')]:
            p=folder/name;actual=sha(p);assert actual==ex[key];dependencies.append({'path':str(p),'sha256':actual})
        ids,folds,early,H,outer=data(det);assert H.shape==(2257,3,DETECTORS[det]) and np.isfinite(H).all()
        assert ids.id.nunique()==2257 and ids.base_id.nunique()==2010
        for of in range(5):
            train=outer!=of
            for inf in range(4):
                inn=np.array([int(folds.loc[b,f'inner_fold_outer_{of}']) if train[i] else -1 for i,b in enumerate(ids.base_id)])
                es=early[(early.outer_fold==of)&(early.inner_fold==inf)]
                assert set(es.base_id)==set(ids.base_id[train&(inn!=inf)]) and not es.base_id.duplicated().any()
        # Verify dimensions, absence of x, differentiability and exact arithmetic definitions.
        for variant in VARIANTS:
            net=ResponseModel(DETECTORS[det],variant);hh=torch.randn(5,3,DETECTORS[det],requires_grad=True);ss,rr=net(selected(hh,variant));ss.sum().backward()
            assert rr.shape==(5,32 if variant.endswith('concat') else 16) and torch.isfinite(ss).all()
            if '_no_x_' in variant:assert torch.count_nonzero(hh.grad[:,0])==0
    pd.DataFrame(dependencies).to_csv(ROOT/'readonly_dependencies.csv',index=False)
    dump(ROOT/'training_input_validation.json',{'status':'PASSED','images':2257,'base_groups':2010,'detectors':list(DETECTORS),'variants':12,'no_x_gradient_test':'PASSED','hostname':platform.node(),'python':sys.version,'torch':torch.__version__,'device':'CPU','threads_per_worker':1})

def main():
    start=time.time();verify();dump(ROOT/'pipeline_status.json',{'phase':'TRAINING','status':'RUNNING'})
    tasks=[(d,v,s,o) for v in VARIANTS for d in DETECTORS for s in CONFIG['seeds'] for o in range(5)]
    with ProcessPoolExecutor(max_workers=CONFIG['workers']) as pool:
        futures={pool.submit(task,s):s for s in tasks}
        for future in as_completed(futures):future.result()
    dump(ROOT/'training_summary.json',{'status':'COMPLETE','tasks':len(tasks),'probe_fits':len(tasks)*4,'inner_refits':len(tasks)*4,'outer_refits':len(tasks),'total_fits':len(tasks)*9,'seconds':time.time()-start,'detector_forwards':0,'VAE_calls':0})
    print('TRAINING_COMPLETE',time.time()-start,flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(ROOT/'pipeline_status.json',{'phase':'TRAINING','status':'FAILED','error':str(e),'traceback':traceback.format_exc()});raise
