import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,sys,platform,resource,random
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch,joblib,sklearn,scipy
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
from r03_common import *
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
class ResponseExtractor(torch.nn.Module):
    def __init__(self,d):
        super().__init__();self.P=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU());self.E_J=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU());self.E_R=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU())
    def forward(self,h):
        e=self.P(h);return torch.cat([self.E_J(torch.cat([e[:,0],e[:,1]],1)),self.E_R(torch.cat([e[:,0],e[:,2]],1))],1)
class Model(torch.nn.Module):
    def __init__(self,d,variant):
        super().__init__();self.structure=variant[0]
        if self.structure=='S':self.response_extractor=ResponseExtractor(d);self.fusion_mlp=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
        else:self.P=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU());self.concat_mlp=torch.nn.Sequential(torch.nn.Linear(96,27),torch.nn.ReLU(),torch.nn.Linear(27,1))
    def forward(self,h):
        if self.structure=='S':r=self.response_extractor(h);s=self.fusion_mlp(r)
        else:r=self.P(h).reshape(len(h),96);s=self.concat_mlp(r)
        return s.flatten(),r
def balanced(y):
    counts=np.bincount(y,minlength=2);assert (counts>0).all();return len(y)/(2*counts)
def fit(H,y,tr,seed,epochs,path,ids,context,stop=None):
    assert not Path(str(path)+'.started.json').exists(),str(path)
    assert not (tr&stop).any() if stop is not None else True
    assert not (ids.group[tr]==context['target']).any()
    t0=time.time();dump(str(path)+'.started.json',{'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**context,'seed':seed,'status':'started; may not silently retry'})
    d=H.shape[-1];variant=context['variant'];scaler=StandardScaler().fit(H[tr].reshape(-1,d));xx=torch.from_numpy(scaler.transform(H.reshape(-1,d)).reshape(H.shape).astype(np.float32));yy=torch.tensor(y,dtype=torch.float32)
    weights=torch.tensor(balanced(y[tr]),dtype=torch.float32);torch.manual_seed(seed);random.seed(seed);model=Model(d,variant);pc=32*d+(2657 if variant[0]=='S' else 2679);assert sum(p.numel() for p in model.parameters())==pc
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay']);rng=np.random.default_rng(seed);idx=np.flatnonzero(tr)
    best=float('inf');bestepoch=0;bad=0;hist=[];beststate=None;steps=0
    for epoch in range(1,epochs+1):
        model.train();perm=rng.permutation(idx);loss_sum=0
        for begin in range(0,len(idx),CONFIG['batch_size']):
            batch=perm[begin:begin+CONFIG['batch_size']];opt.zero_grad(set_to_none=True);scores,_=model(xx[batch]);loss=(torch.nn.functional.binary_cross_entropy_with_logits(scores,yy[batch],reduction='none')*weights[y[batch]]).mean();assert torch.isfinite(loss);loss.backward();opt.step();steps+=1;loss_sum+=float(loss.detach())*len(batch)
        model.eval();val=None
        if stop is not None:
            with torch.no_grad():
                si=np.flatnonzero(stop);s,_=model(xx[si]);losses=torch.nn.functional.binary_cross_entropy_with_logits(s,yy[si],reduction='none');val=float((losses*weights[y[si]]).sum()/weights[y[si]].sum())
            if val<best:best=val;bestepoch=epoch;bad=0;beststate={k:v.clone() for k,v in model.state_dict().items()}
            else:bad+=1
        hist.append({'epoch':epoch,'train_weighted_BCE_batch_mean':loss_sum/len(idx),'early_stop_weighted_BCE':val})
        if stop is not None and bad>=CONFIG['patience']:break
    laststate={k:v.clone() for k,v in model.state_dict().items()}
    if stop is not None:model.load_state_dict(beststate)
    model.eval()
    with torch.no_grad():scores,r=model(xx);scores=scores.numpy().astype(float);r=r.numpy()
    assert np.isfinite(scores).all() and np.isfinite(r).all()
    meta={**context,'seed':seed,'epochs_executed':epoch,'selected_epoch':bestepoch if stop is not None else epochs,'dimension':d,'parameter_count':pc,'optimizer_steps':steps,'fit_seconds':time.time()-t0,'score_definition':'supervised add-on pre-sigmoid output on 32-D relations' if variant[0]=='S' else 'supervised add-on pre-sigmoid output on 96-D concatenated projections','class_weights':weights.tolist(),'train_images':int(tr.sum()),'train_base_groups':int(ids.base_id[tr].nunique()),'scaler_fit_branch_rows':int(tr.sum()*3),'train_ID_sha256':hashlib.sha256('\n'.join(ids.id[tr]).encode()).hexdigest(),'config_sha256':sha(ROOT/'config.json'),'code_sha256':sha(__file__),'features_sha256':context['features_sha256']}
    joblib.dump(scaler,str(path)+'.scaler.joblib')
    torch.save({'state_dict':model.state_dict(),'last_state_dict':laststate,'best_state_dict':beststate,'optimizer_state_dict':opt.state_dict(),'numpy_rng_state':rng.bit_generator.state,'torch_rng_state':torch.get_rng_state(),'python_rng_state':random.getstate(),'last_epoch':epoch,'best_epoch':bestepoch,'best_loss':best,'bad_epochs':bad,'meta':meta},str(path)+'.pt')
    pd.DataFrame(hist).to_csv(str(path)+'.history.csv',index=False)
    roles=np.where(tr,'fit' if stop is not None else 'train',np.where(stop,'early_stop','held_out') if stop is not None else 'held_out')
    a={'id':ids.id.to_numpy(str),'base_id':ids.base_id.to_numpy(str),'role':roles,'score':scores,'model_sha256':np.array(sha(str(path)+'.pt')),'scaler_sha256':np.array(sha(str(path)+'.scaler.joblib')),'feature_manifest_sha256':np.array(context['feature_manifest_sha256'])}
    if path.name=='outer_model':a['r']=r
    np.savez_compressed(str(path)+'.predictions.npz',**a);dump(str(path)+'.json',meta)
    dump(str(path)+'.completed.json',{'model_sha256':sha(str(path)+'.pt'),'scaler_sha256':sha(str(path)+'.scaler.joblib'),'prediction_sha256':sha(str(path)+'.predictions.npz'),'optimizer_steps':steps,'status':'COMPLETE'})
    return scores,meta
def task(spec):
    target,det,v,seed,of=spec;name=f'{v}_seed{seed}';t0=time.time();out=taskdir(target,det,name,of);out.mkdir(parents=True,exist_ok=False)
    ids,folds,early,H,outer=data(det);H=H[:,CONFIG['variants'][v],:];n=len(ids);y=ids.label.to_numpy(int);train,test,inn,parts=split(ids,folds,early,outer,target,of);families=[g for g in FAMILIES if g!=target]
    context={'target':target,'detector':det,'variant':v,'method':name,'outer_fold':of,'features_sha256':sha(SOURCE/det/'features.npy'),'feature_manifest_sha256':sha(SOURCE/det/'feature_manifest.csv')}
    inscore=np.full(n,np.nan);epochs=[];allpred=[];details=[];grid=[]
    for inf,(ft,es,tr,va) in enumerate(parts):
        _,probe=fit(H,y,ft,seed,CONFIG['max_epochs'],out/f'inner{inf}_probe',ids,{**context,'inner_fold':inf,'phase':'probe'},stop=es);ep=probe['selected_epoch'];epochs.append(ep);details.append(probe)
        s,meta=fit(H,y,tr,seed,ep,out/f'inner{inf}_model',ids,{**context,'inner_fold':inf,'phase':'inner_refit'});inscore[va]=s[va];details.append(meta)
        aa=aucs(ids,s,va,families);ta=aucs(ids,s,tr,families);grid.append({'target':target,'detector':det,'method':name,'seed':seed,'outer_fold':of,'inner_fold':inf,'epoch':ep,**aa,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-aa['macro_AUC']})
        frame=ids.loc[va,['id','base_id','group','label']].copy();frame['target']=target;frame['detector']=det;frame['method']=name;frame['seed']=seed;frame['outer_fold']=of;frame['inner_fold']=inf;frame['score']=s[va];frame['probability']=expit(s[va]);frame['model_source']=str(out/f'inner{inf}_model.pt');allpred.append(frame)
    assert np.isfinite(inscore[train]).all();th=threshold(inscore[train&(y==0)]);ep=int(math.floor(np.median(epochs)+.5));s,meta=fit(H,y,train,seed,ep,out/'outer_model',ids,{**context,'inner_fold':-1,'phase':'outer_refit'});details.append(meta)
    ta=aucs(ids,s,train,families);va=aucs(ids,s,test,[target]);p=ids.loc[test,['id','base_id','group','label']].copy();p['target']=target;p['detector']=det;p['method']=name;p['seed']=seed;p['outer_fold']=of;p['score']=s[test];p['probability']=expit(s[test]);p['threshold']=th;p['prediction']=(s[test]>th).astype(int);p['correct']=(p.prediction==p.label).astype(int);p['model_source']=str(out/'outer_model.pt');p.to_csv(out/'outer_predictions.csv',index=False)
    pd.concat(allpred,ignore_index=True).to_csv(out/'inner_oof_predictions.csv.gz',index=False);pd.DataFrame(grid).to_csv(out/'inner_metrics.csv',index=False);dump(out/'fit_details.json',details)
    result={**context,'seed':seed,'epoch':ep,'inner_epochs':epochs,'threshold':th,'threshold_source':'own four inner OOF Real, target excluded','calibration_Real_n':int((train&(y==0)).sum()),'calibration_FP':int((inscore[train&(y==0)]>th).sum()),'AUC':va['macro_AUC'],'training_families':families,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-va['macro_AUC'],'gap_interpretation':'training families versus held-out target; combines fitting and family shift','score_definition':meta['score_definition'],'outer_fit':meta,'task_wall_seconds':time.time()-t0,'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    dump(out/'result.json',result);print('TASK_COMPLETE',target,det,name,of,'epochs',epochs,'outer',ep,'seconds',round(time.time()-t0,1),flush=True);return result
def smoke():
    check_lock();rows=[];seed=CONFIG['smoke']['seed'];folder=ROOT/'smoke';folder.mkdir(exist_ok=False)
    for det in DETECTORS:
        ids,folds,early,H,outer=data(det);y=ids.label.to_numpy(int);ft,es,tr,va=split(ids,folds,early,outer,'SD2.1',0)[3][0]
        H=H[:,[0,1,2],:];d=H.shape[-1];scaler=StandardScaler().fit(H[ft].reshape(-1,d));ix=np.flatnonzero(ft);rng=np.random.default_rng(seed)
        for v in ['S_R','D_R']:
            torch.manual_seed(seed);m=Model(d,v);opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.01);w=torch.tensor(balanced(y[ft]),dtype=torch.float32);used=[]
            for step in range(2):
                batch=rng.permutation(ix)[:64];used.extend(ids.id[batch]);x=torch.from_numpy(scaler.transform(H[batch].reshape(-1,d)).reshape(64,3,d).astype(np.float32));s,r=m(x);assert s.shape==(64,) and r.shape==(64,32 if v[0]=='S' else 96);assert torch.isfinite(r).all();loss=(torch.nn.functional.binary_cross_entropy_with_logits(s,torch.tensor(y[batch],dtype=torch.float32),reduction='none')*w[y[batch]]).mean();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters());opt.step()
            torch.save({'state_dict':m.state_dict(),'optimizer_state_dict':opt.state_dict(),'seed':seed,'optimizer_steps':2,'used_IDs':used,'formal_initialization_allowed':False},folder/f'{det}_{v}.pt');rows.append({'detector':det,'structure':v[0],'seed':seed,'optimizer_steps':2,'batch_size':64,'target':'SD2.1','outer_fold':0,'inner_fold':0,'performance_metrics_computed':False})
    pd.DataFrame(rows).to_csv(folder/'tasks.csv',index=False);dump(folder/'summary.json',{'status':'PASSED','tasks':6,'optimizer_steps':12,'models_discarded_for_formal_training':True,'metrics_computed':False})
def main():
    check_lock();t=time.time();assert json.loads((ROOT/'smoke/summary.json').read_text())['status']=='PASSED'
    dump(ROOT/'dependencies.json',{'hostname':platform.node(),'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__,'training_device':'CPU','workers':24,'threads_each':1,'TF32':False,'autocast':False})
    tasks=[(g,d,v,s,of) for g in FAMILIES for d in DETECTORS for v in CONFIG['variants'] for s in CONFIG['seeds'] for of in range(5)]
    with ProcessPoolExecutor(max_workers=CONFIG['training']['workers']) as pool:
        jobs={pool.submit(task,s):s for s in tasks}
        for f in as_completed(jobs):f.result()
    dump(ROOT/'training_summary.json',{'status':'COMPLETE','tasks':len(tasks),'probe_fits':3240,'inner_refits':3240,'outer_refits':810,'total_fits':7290,'wall_seconds':time.time()-t,'VAE_calls':0,'image_encoding_calls':0,'detector_forwards':0,'deployment_refits':0})
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='smoke':smoke()
    else:main()
