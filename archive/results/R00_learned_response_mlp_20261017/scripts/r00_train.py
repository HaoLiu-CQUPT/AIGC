import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,time,hashlib,math,sys,platform,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import torch,joblib,sklearn,scipy
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1];E01=ROOT.parent/'E01_dda_author_no_generation_jpeg_20261014';E03=ROOT.parent/'E03_dda_author_fuser_comparison_20261014';F=ROOT/'frozen_E00'
CONFIG=json.loads((ROOT/'config.json').read_text());SEEDS=CONFIG['seeds'];VARIANTS=CONFIG['variants'];FAMILIES=['SD2.1','SD3.5','FLUX.1']
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str})
def data():
    ids=read(F/'development_ids.csv');folds=read(F/'group_folds.csv').set_index('base_id');early=read(F/'mlp_early_stop_groups.csv')
    manifest=read(ROOT/'feature_manifest.csv');h=np.load(ROOT/'features.npy',mmap_mode='r')
    ix=manifest.pivot(index='id',columns='branch',values='feature_index').loc[ids.id,CONFIG['branches']].to_numpy(int)
    H=np.asarray(h[ix],dtype=np.float32);outer=folds.loc[ids.base_id,'outer_fold'].to_numpy(int)
    return ids,folds,early,H,outer
def aucs(ids,s,index):
    a={}
    for g in FAMILIES:
        m=index&ids.group.isin(['Real',g]).to_numpy();a[g+'_AUC']=float(roc_auc_score(ids.label.to_numpy()[m],s[m]))
    a['macro_AUC']=float(np.mean(list(a.values())));a['worst_AUC']=min(a[g+'_AUC'] for g in FAMILIES);a['worst_group']=min(FAMILIES,key=lambda g:a[g+'_AUC']);return a
def threshold(real):
    assert len(real)>0 and np.isfinite(real).all();t=float(np.sort(real)[len(real)-1-math.floor(.05*len(real))]);assert (real>t).sum()<=math.floor(.05*len(real));return t
def wilson(k,n):
    z=1.959963984540054;den=1+z*z/n;c=(k/n+z*z/(2*n))/den;h=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den;return float(c-h),float(c+h)
class ResponseExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__();self.P=torch.nn.Sequential(torch.nn.Linear(1024,32),torch.nn.ReLU());self.E_J=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU());self.E_R=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU())
    def forward(self,h):
        e=self.P(h);return torch.cat([self.E_J(torch.cat([e[:,0],e[:,1]],dim=1)),self.E_R(torch.cat([e[:,0],e[:,2]],dim=1))],dim=1)
class ResponseModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.response_extractor=ResponseExtractor();self.fusion_mlp=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
    def forward(self,h):
        r=self.response_extractor(h);return self.fusion_mlp(r).flatten(),r
def balanced(y):return len(y)/(2*np.bincount(y,minlength=2))
def fit(H,y,tr,seed,epochs,path,ids,stop=None):
    t0=time.time();assert not (tr&stop).any() if stop is not None else True
    scaler=StandardScaler().fit(H[tr].reshape(-1,1024));xx=torch.from_numpy(scaler.transform(H.reshape(-1,1024)).reshape(H.shape).astype(np.float32));yy=torch.tensor(y,dtype=torch.float32)
    weights=torch.tensor(balanced(y[tr]),dtype=torch.float32);torch.manual_seed(seed);model=ResponseModel();assert sum(p.numel() for p in model.parameters())==35425
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay']);rng=np.random.default_rng(seed);idx=np.flatnonzero(tr)
    best=float('inf');bestepoch=0;bad=0;hist=[];beststate=None
    for epoch in range(1,epochs+1):
        model.train();perm=rng.permutation(idx);loss_sum=0
        for begin in range(0,len(idx),CONFIG['batch_size']):
            batch=perm[begin:begin+CONFIG['batch_size']];opt.zero_grad(set_to_none=True);scores,_=model(xx[batch]);loss=(torch.nn.functional.binary_cross_entropy_with_logits(scores,yy[batch],reduction='none')*weights[y[batch]]).mean();assert torch.isfinite(loss);loss.backward();opt.step();loss_sum+=float(loss)*len(batch)
        model.eval();val=None
        if stop is not None:
            with torch.no_grad():
                si=np.flatnonzero(stop);s,_=model(xx[si]);losses=torch.nn.functional.binary_cross_entropy_with_logits(s,yy[si],reduction='none');val=float((losses*weights[y[si]]).sum()/weights[y[si]].sum())
            if val<best:best=val;bestepoch=epoch;bad=0;beststate={k:v.clone() for k,v in model.state_dict().items()}
            else:bad+=1
        hist.append({'epoch':epoch,'train_weighted_BCE_batch_mean':loss_sum/len(idx),'early_stop_weighted_BCE':val})
        if stop is not None and bad>=CONFIG['patience']:break
    if stop is not None:model.load_state_dict(beststate)
    model.eval()
    with torch.no_grad():scores,r=model(xx);scores=scores.numpy().astype(float);r=r.numpy()
    assert np.isfinite(scores).all() and np.isfinite(r).all()
    meta={'seed':seed,'epochs_executed':epoch,'selected_epoch':bestepoch if stop is not None else epochs,'early_stopped':stop is not None and epoch<epochs,'best_early_stop_BCE':best if stop is not None else None,'parameter_count':35425,'response_extractor_parameter_count':34880,'fusion_parameter_count':545,'fit_seconds':time.time()-t0,'score_definition':'pre-sigmoid independent fusion MLP output on learned 32-D response; not detector logit','class_weights':weights.tolist(),'train_images':int(tr.sum()),'train_base_groups':int(ids.loc[tr,'base_id'].nunique()),'scaler_fit_branch_rows':int(tr.sum()*3),'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'config_sha256':sha(ROOT/'config.json'),'features_sha256':json.loads((ROOT/'extraction_summary.json').read_text())['features_sha256']}
    joblib.dump(scaler,str(path)+'.scaler.joblib');torch.save({'state_dict':model.state_dict(),'meta':meta},str(path)+'.pt');dump(str(path)+'.json',meta)
    pd.DataFrame(hist).to_csv(str(path)+'.history.csv',index=False)
    # Save validation/train roles with each representation's exact model source.
    if stop is None:
        roles=np.where(tr,'train','held_out');np.savez_compressed(str(path)+'.responses.npz',id=ids.id.to_numpy(str),base_id=ids.base_id.to_numpy(str),role=roles,r=r,score=scores,model_file=np.array(path.name+'.pt'),model_sha256=np.array(sha(str(path)+'.pt')),scaler_sha256=np.array(sha(str(path)+'.scaler.joblib')),feature_manifest_sha256=np.array(sha(ROOT/'feature_manifest.csv')))
    return scores,meta
def specs():return [(f'{v}_seed{s}',v,s) for v in VARIANTS for s in SEEDS]
def task(spec):
    name,variant,seed,of=spec;t0=time.time();out=ROOT/'tasks'/f'{name}_outer{of}';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    ids,folds,early,H,outer=data();H=H[:,VARIANTS[variant],:];n=len(ids);y=ids.label.to_numpy(int);bases=ids.base_id.to_numpy();train=outer!=of;valid=~train
    assert set(bases[train]).isdisjoint(bases[valid]);inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if train[i] else -1 for i,b in enumerate(bases)])
    inscore=np.full(n,np.nan);epochs=[];allpred=[];details=[];grid=[]
    for inf in range(4):
        tr=train&(inn!=inf);va=train&(inn==inf);roles=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role;assert set(roles.index)==set(bases[tr])
        es=tr&np.array([roles.get(b)=='early_stop' for b in bases]);ft=tr&~es
        assert set(bases[ft]).isdisjoint(bases[es]) and set(bases[es]).isdisjoint(bases[va])
        _,probe=fit(H,y,ft,seed,CONFIG['max_epochs'],out/f'inner{inf}_probe',ids,stop=es);ep=probe['selected_epoch'];epochs.append(ep);details.append({'phase':'probe','inner_fold':inf,**probe})
        s,meta=fit(H,y,tr,seed,ep,out/f'inner{inf}_model',ids);inscore[va]=s[va];details.append({'phase':'inner_refit','inner_fold':inf,**meta})
        aa=aucs(ids,s,va);ta=aucs(ids,s,tr);grid.append({'method':name,'seed':seed,'outer_fold':of,'inner_fold':inf,'epoch':ep,**aa,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-aa['macro_AUC']})
        frame=ids.loc[va,['id','base_id','group','label']].copy();frame['method']=name;frame['seed']=seed;frame['outer_fold']=of;frame['inner_fold']=inf;frame['score']=s[va];frame['probability']=expit(s[va]);frame['model_source']=str(out/f'inner{inf}_model.pt');allpred.append(frame)
    assert np.isfinite(inscore[train]).all();th=threshold(inscore[train&(y==0)]);ep=int(math.floor(np.median(epochs)+.5));vs,meta=fit(H,y,train,seed,ep,out/'outer_model',ids);details.append({'phase':'outer_refit',**meta})
    va=aucs(ids,vs,valid);ta=aucs(ids,vs,train);p=ids.loc[valid,['id','base_id','group','label']].copy();p['method']=name;p['seed']=seed;p['outer_fold']=of;p['score']=vs[valid];p['probability']=expit(vs[valid]);p['threshold']=th;p['prediction']=(vs[valid]>th).astype(int);p['correct']=(p.prediction==p.label).astype(int);p['model_source']=str(out/'outer_model.pt');p.to_csv(out/'outer_predictions.csv',index=False)
    inner=pd.concat(allpred,ignore_index=True);inner.to_csv(out/'inner_oof_predictions.csv.gz',index=False);pd.DataFrame(grid).to_csv(out/'inner_metrics.csv',index=False);dump(out/'fit_details.json',details)
    real=train&(y==0);result={'method':name,'variant':variant,'seed':seed,'outer_fold':of,'epoch':ep,'inner_epochs':epochs,'epoch_rule':'median inner early-stop best epochs rounded half up; full training refit','configuration_selection':'none; fixed before smoke','threshold':th,'threshold_source':'four inner OOF Real scores from this outer training set only','calibration_Real_n':int(real.sum()),'calibration_FP':int((inscore[real]>th).sum()),**va,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-va['macro_AUC'],'score_definition':meta['score_definition'],'outer_fit':meta,'task_wall_seconds':time.time()-t0,'cpu_seconds':resource.getrusage(resource.RUSAGE_SELF).ru_utime,'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    dump(out/'result.json',result);print('TASK_COMPLETE',name,of,'epochs',epochs,'outer',ep,'seconds',round(time.time()-t0,1),flush=True);return result
def verify():
    ex=json.loads((ROOT/'extraction_summary.json').read_text());assert ex['status']=='COMPLETE' and ex['all_logit_comparisons_passed']
    assert sha(ROOT/'features.npy')==ex['features_sha256'] and sha(ROOT/'feature_manifest.csv')==ex['feature_manifest_sha256']
    lock=json.loads((ROOT/'protocol_lock.json').read_text())
    for name,h in lock['sha256'].items():assert sha(ROOT/name)==h
    for p,k in [(F/'group_folds.csv','fold_sha256'),(F/'mlp_early_stop_groups.csv','early_stop_sha256')]:assert sha(p)==CONFIG[k]
    ids,folds,early,H,outer=data();assert H.shape==(2257,3,1024) and np.isfinite(H).all();assert ids.base_id.nunique()==2010 and ids.id.nunique()==2257
    for of in range(5):
        train=outer!=of;inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if train[i] else -1 for i,b in enumerate(ids.base_id)])
        for inf in range(4):
            tr=train&(inn!=inf);es=early[(early.outer_fold==of)&(early.inner_fold==inf)];assert not es.base_id.duplicated().any() and set(es.base_id)==set(ids.base_id[tr]) and set(es.role)=={'fit','early_stop'}
    dump(ROOT/'input_validation.json',{'status':'PASSED','images':len(ids),'base_groups':2010,'h_shape':list(H.shape),'early_stop_rows':len(early),'full_folds_and_early_stop_read':True,'group_counts':ids.groupby('group').size().to_dict(),'config_sha256':sha(ROOT/'config.json'),'training_code_sha256':sha(__file__)})
    dump(ROOT/'training_code_lock.json',{'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'code_sha256':{p.name:sha(p) for p in (ROOT/'scripts').glob('r00_*.py')}})
    dump(ROOT/'dependencies.json',{'hostname':platform.node(),'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__,'threads':torch.get_num_threads(),'training_device':'CPU'})
def main():
    t=time.time();verify();tasks=[(n,v,s,of) for n,v,s in specs() for of in range(5)]
    with ProcessPoolExecutor(max_workers=CONFIG['training']['workers']) as pool:
        jobs={pool.submit(task,s):s for s in tasks}
        for future in as_completed(jobs):future.result()
    dump(ROOT/'training_summary.json',{'status':'COMPLETE','tasks':len(tasks),'probe_fits':240,'inner_refits':240,'outer_refits':60,'wall_seconds':time.time()-t,'training_GPU_used':False,'detector_forwards':0,'VAE_calls':0,'full_development_refit':False})
    print('TRAINING_COMPLETE',time.time()-t,flush=True)
if __name__=='__main__':main()
