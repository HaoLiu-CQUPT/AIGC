import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,csv,time,hashlib,math,sys,platform,resource,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import torch,joblib,sklearn,scipy
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
E01=ROOT.parent/'E01_dda_author_no_generation_jpeg_20261014'
F=ROOT/'frozen_E00'
SEEDS=[20261014,20261015,20261016]
FAMILIES=['SD2.1','SD3.5','FLUX.1']
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str})
def data():
    ids=read(F/'development_ids.csv')
    folds=read(F/'group_folds.csv').set_index('base_id')
    cache=read(E01/'shared_raw_logits.csv')
    z=cache.pivot(index='id',columns='branch',values='logit').loc[ids.id,['x','J80','J80R21']].to_numpy()
    x,j,jr=z.T
    X=np.column_stack([x,j-x,jr-j])
    outer=folds.loc[ids.base_id,'outer_fold'].to_numpy(int)
    early=read(F/'mlp_early_stop_groups.csv')
    return ids,folds,early,X,outer
def aucs(ids,s,index):
    a={}
    for g in FAMILIES:
        m=index&ids.group.isin(['Real',g]).to_numpy()
        a[g+'_AUC']=float(roc_auc_score(ids.label.to_numpy()[m],s[m]))
    a['macro_AUC']=float(np.mean(list(a.values())))
    a['worst_AUC']=min(a[g+'_AUC'] for g in FAMILIES)
    a['worst_group']=min(FAMILIES,key=lambda g:a[g+'_AUC'])
    return a
def threshold(real):
    assert len(real)>0 and np.isfinite(real).all()
    t=float(np.sort(real)[len(real)-1-math.floor(.05*len(real))])
    assert (real>t).sum()<=math.floor(.05*len(real))
    return t
def wilson(k,n):
    z=1.959963984540054;den=1+z*z/n;c=(k/n+z*z/(2*n))/den
    h=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return float(c-h),float(c+h)
def params(kind):
    if kind=='LR_tuned':return [{'C':c} for c in [.1,1.,10.]]
    if kind=='RF':return [{'max_depth':d,'min_samples_leaf':l} for d,l in itertools.product([3,6],[10,30])]
    if kind=='MLP':return [{'width':w,'weight_decay':d} for w,d in itertools.product([16,32],[1e-4,1e-2])]
    return [{'C':1.}]
def network(width):return torch.nn.Sequential(torch.nn.Linear(3,width),torch.nn.ReLU(),torch.nn.Linear(width,1))
def balanced(y):return len(y)/(2*np.bincount(y,minlength=2))
def mlp_fit(X,y,tr,p,seed,epochs,stop=None,path=None):
    started=time.time();scaler=StandardScaler().fit(X[tr]);xx=torch.tensor(scaler.transform(X),dtype=torch.float32)
    yy=torch.tensor(y,dtype=torch.float32);weights=torch.tensor(balanced(y[tr]),dtype=torch.float32)
    torch.manual_seed(seed);model=network(p['width'])
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=p['weight_decay'])
    rng=np.random.default_rng(seed);idx=np.flatnonzero(tr)
    best=float('inf');bestepoch=0;bad=0;hist=[];beststate=None
    for epoch in range(1,epochs+1):
        model.train()
        permutation=rng.permutation(idx)
        for begin in range(0,len(idx),64):
            batch=permutation[begin:begin+64]
            opt.zero_grad(set_to_none=True)
            output=model(xx[batch]).flatten()
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(output,yy[batch],reduction='none')*weights[y[batch]]).mean()
            loss.backward();opt.step()
        if stop is not None:
            model.eval()
            with torch.no_grad():
                si=np.flatnonzero(stop);out=model(xx[si]).flatten()
                losses=torch.nn.functional.binary_cross_entropy_with_logits(out,yy[si],reduction='none')
                val=float((losses*weights[y[si]]).sum()/weights[y[si]].sum())
            hist.append({'epoch':epoch,'early_stop_weighted_BCE':val})
            if val<best:
                best=val;bestepoch=epoch;bad=0;beststate={k:v.clone() for k,v in model.state_dict().items()}
            else:bad+=1
            if bad>=30:break
    if stop is not None:model.load_state_dict(beststate)
    model.eval()
    with torch.no_grad():scores=model(xx).flatten().numpy().astype(float)
    assert np.isfinite(scores).all()
    meta={'params':p,'seed':seed,'epochs_executed':epoch,'selected_epoch':bestepoch if stop is not None else epochs,'early_stopped':stop is not None and epoch<epochs,'best_early_stop_BCE':best if stop is not None else None,'parameter_count':sum(v.numel() for v in model.parameters()),'fit_seconds':time.time()-started,'score_definition':'MLP pre-sigmoid scalar output; fusion score, not detector logit','class_weights':weights.tolist(),'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist()}
    if path:
        joblib.dump(scaler,str(path)+'.scaler.joblib')
        torch.save({'state_dict':model.state_dict(),'meta':meta},str(path)+'.pt')
        dump(str(path)+'.json',meta)
        if hist:pd.DataFrame(hist).to_csv(str(path)+'.history.csv',index=False)
    return scores,meta
def fit(kind,X,y,tr,p,seed,path,epochs=None):
    if kind=='MLP':return mlp_fit(X,y,tr,p,seed,epochs,path=path)
    t=time.time()
    scaler=StandardScaler().fit(X[tr]);sx=scaler.transform(X)
    if kind=='RF':
        model=RandomForestClassifier(n_estimators=300,**p,class_weight='balanced',random_state=seed,n_jobs=1,oob_score=False)
    else:model=LogisticRegression(**p,penalty='l2',solver='liblinear',max_iter=5000,class_weight='balanced',random_state=20261014)
    model.fit(sx[tr],y[tr])
    scores=model.predict_proba(sx)[:,1] if kind=='RF' else model.decision_function(sx)
    meta={'params':p,'seed':seed,'fit_seconds':time.time()-t,'score_definition':'RF predict_proba Fake' if kind=='RF' else 'LR decision_function','class_weights':balanced(y[tr]).tolist(),'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist()}
    if kind=='RF':meta.update(tree_count=300,node_count=sum(t.tree_.node_count for t in model.estimators_),parameter_count=None,parameter_count_note='tree nodes and serialized bytes reported; no dense parameter count')
    else:
        assert model.n_iter_.max()<5000
        meta.update(parameter_count=int(model.coef_.size+model.intercept_.size),iterations=int(model.n_iter_.max()),converged=True)
    joblib.dump({'scaler':scaler,'model':model,'meta':meta},str(path)+'.joblib');dump(str(path)+'.json',meta)
    return scores,meta
def task(spec):
    name,kind,seed,of=spec;t0=time.time();ids,folds,early,X,outer=data();n=len(ids);y=ids.label.to_numpy(int)
    out=ROOT/'tasks'/f'{name}_outer{of}';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    if kind=='B0_LR':X=X[:,:1]
    if kind=='BJ':X=X[:,:2]
    if kind=='Full_B0_raw':
        full=read(E01/'full_image_B0_logits.csv').set_index('id');X=full.loc[ids.id,'logit'].to_numpy()[:,None]
    train=outer!=of;valid=~train;bases=ids.base_id.to_numpy()
    assert set(bases[train]).isdisjoint(bases[valid])
    inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if train[i] else -1 for i,b in enumerate(bases)])
    grid=[];gridrows=[];allpred=[];fitrows=[];configs=params(kind)
    for ci,p in enumerate(configs):
        inscore=np.full(n,np.nan);epochs=[]
        for inf in range(4):
            tr=train&(inn!=inf);va=train&(inn==inf)
            assert set(bases[tr]).isdisjoint(bases[va])
            stem=out/f'config{ci}_inner{inf}'
            if kind.endswith('_raw'):
                s=X[:,0];meta={'fit_seconds':0,'parameter_count':0,'score_definition':'direct cached detector raw logit'}
            else:
                epoch=None
                if kind=='MLP':
                    roles=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role
                    assert set(roles.index)==set(bases[tr])
                    es=tr&np.array([roles.get(b)=='early_stop' for b in bases]);ft=tr&~es
                    assert set(bases[ft]).isdisjoint(bases[es]) and set(bases[es]).isdisjoint(bases[va])
                    _,probe=mlp_fit(X,y,ft,p,seed,500,stop=es,path=out/f'config{ci}_inner{inf}_probe')
                    epoch=probe['selected_epoch'];epochs.append(epoch)
                    fitrows.append({'phase':'probe','config_index':ci,'inner_fold':inf,'train_n':int(ft.sum()),'early_stop_n':int(es.sum()),**probe})
                s,meta=fit(kind,X,y,tr,p,seed,stem,epoch)
            inscore[va]=s[va]
            aa=aucs(ids,s,va);ta=aucs(ids,s,tr)
            gridrows.append({'method':name,'seed':seed,'outer_fold':of,'config_index':ci,'params':json.dumps(p),'inner_fold':inf,'epoch':epoch if kind=='MLP' else None,**aa,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-aa['macro_AUC'],**meta})
            fitrows.append({'phase':'inner_refit','config_index':ci,'inner_fold':inf,'train_n':int(tr.sum()),**meta})
            pp=expit(s) if kind!='RF' else s
            frame=ids.loc[va,['id','base_id','group','label']].copy();frame['method']=name;frame['seed']=seed;frame['outer_fold']=of;frame['inner_fold']=inf;frame['config_index']=ci;frame['score']=s[va];frame['probability']=pp[va]
            allpred.append(frame)
        objective=float(np.mean([r['macro_AUC'] for r in gridrows if r['config_index']==ci]))
        grid.append({'config_index':ci,'params':p,'mean_inner_macro_AUC':objective,'epochs':epochs,'scores':inscore})
    chosen=max(grid,key=lambda r:r['mean_inner_macro_AUC']);ci=chosen['config_index'];p=chosen['params'];s=chosen['scores']
    assert np.isfinite(s[train]).all()
    th=threshold(s[train&(y==0)])
    epoch=int(math.floor(np.median(chosen['epochs'])+.5)) if kind=='MLP' else None
    if kind.endswith('_raw'):vs=X[:,0];meta={'fit_seconds':0,'parameter_count':0,'score_definition':'direct cached detector raw logit'}
    else:vs,meta=fit(kind,X,y,train,p,seed,out/'outer_model',epoch)
    va=aucs(ids,vs,valid);ta=aucs(ids,vs,train)
    outerpred=ids.loc[valid,['id','base_id','group','label']].copy();outerpred['method']=name;outerpred['seed']=seed;outerpred['outer_fold']=of;outerpred['score']=vs[valid];outerpred['probability']=vs[valid] if kind=='RF' else expit(vs[valid]);outerpred['threshold']=th;outerpred['prediction']=(vs[valid]>th).astype(int);outerpred['correct']=(outerpred.prediction==outerpred.label).astype(int)
    outerpred.to_csv(out/'outer_predictions.csv',index=False)
    inner=pd.concat(allpred,ignore_index=True);inner['selected_config']=inner.config_index==ci;inner.to_csv(out/'inner_grid_predictions.csv.gz',index=False)
    pd.DataFrame(gridrows).to_csv(out/'inner_grid_metrics.csv',index=False)
    dump(out/'fit_details.json',fitrows)
    real=train&(y==0)
    result={'method':name,'kind':kind,'seed':seed,'outer_fold':of,'selected_config':ci,'params':p,'epoch':epoch,'inner_epochs':chosen['epochs'],'selection_objective':chosen['mean_inner_macro_AUC'],'selection_rule':'mean of four inner macro AUC; ties first grid entry','threshold':th,'threshold_source':'selected configuration 4-inner-fold OOF Real, outer training only','calibration_Real_n':int(real.sum()),'calibration_FP':int((s[real]>th).sum()),**va,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-va['macro_AUC'],'score_definition':meta['score_definition'],'outer_fit':meta,'task_wall_seconds':time.time()-t0,'cpu_seconds':resource.getrusage(resource.RUSAGE_SELF).ru_utime,'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    dump(out/'result.json',result);print('TASK_COMPLETE',name,of,round(result['task_wall_seconds'],1),flush=True)
    return result
def verify():
    t=time.time();manifest=json.loads((E01/'shared_cache_manifest.json').read_text());pc=json.loads((F/'protocol_config.json').read_text())
    checks={}
    for p,expected in [(E01/'shared_raw_logits.csv',manifest['sha256']),(F/'group_folds.csv',pc['fold_file_sha256']),(F/'mlp_early_stop_groups.csv',pc['early_stop_file_sha256']),(E01/'preprocess.json',manifest['preprocess_sha256']),(Path('/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth'),manifest['checkpoint_sha256'])]:
        checks[str(p)]={'expected':expected,'actual':sha(p)};assert checks[str(p)]['actual']==expected,str(p)
    ids,folds,early,X,outer=data();cache=read(E01/'shared_raw_logits.csv')
    assert len(ids)==2257 and ids.id.nunique()==2257 and ids.base_id.nunique()==2010
    assert len(cache)==9028 and not cache.duplicated(['id','branch']).any()
    assert cache.groupby('branch').size().to_dict()==dict.fromkeys(['J80','J80R21','R21','x'],2257)
    assert set(cache.id)==set(ids.id) and np.isfinite(cache.logit).all()
    for b,c in cache.groupby('branch'):
        a=c.set_index('id').loc[ids.id]
        assert np.array_equal(a.base_id.to_numpy(),ids.base_id.to_numpy())
        assert np.array_equal(a.label.to_numpy(),ids.label.to_numpy())
        assert np.array_equal(a.group.to_numpy(),ids.group.to_numpy())
    assert set(cache.protocol_version)=={'E00-v1-aligned'} and set(cache.detector)=={'dda_author'}
    assert set(cache.checkpoint_sha256)=={manifest['checkpoint_sha256']} and set(cache.preprocess_sha256)=={manifest['preprocess_sha256']}
    assert np.isfinite(X).all() and set(ids.loc[ids.label==0,'group'])=={'Real'}
    assert all(len(b)==12 and b.isdigit() for b in ids.base_id)
    assert folds.index.nunique()==2010 and len(folds)==2010
    for of in range(5):
        train=outer!=of;inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if train[i] else -1 for i,b in enumerate(ids.base_id)])
        assert set(inn[train])==set(range(4))
        for inf in range(4):
            tr=train&(inn!=inf);es=early[(early.outer_fold==of)&(early.inner_fold==inf)]
            assert not es.base_id.duplicated().any() and set(es.base_id)==set(ids.base_id[tr]) and set(es.role)=={'fit','early_stop'}
    v={'status':'PASSED','hash_checks':checks,'images':len(ids),'base_groups':ids.base_id.nunique(),'branch_counts':cache.groupby('branch').size().to_dict(),'label_counts':ids.groupby('group').size().to_dict(),'early_stop_rows':len(early),'read_entire_folds_and_early_stop':True,'elapsed_seconds':time.time()-t}
    dump(ROOT/'input_validation.json',v)
    dump(ROOT/'dependencies.json',{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'joblib':joblib.__version__,'hostname':platform.node(),'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],'torch_threads':torch.get_num_threads()})
def specs():
    a=[(k,k,20261014) for k in ['B0_raw','Full_B0_raw','B0_LR','BJ','GJ_fixed_LR','LR_tuned']]
    a += [(f'{k}_seed{s}',k,s) for k in ['RF','MLP'] for s in SEEDS]
    return a
def baseline_check():
    frames=[read(ROOT/'tasks'/f'GJ_fixed_LR_outer{of}'/'outer_predictions.csv') for of in range(5)]
    cur=pd.concat(frames).set_index('id').sort_index()
    old=read(E01/'outer_predictions.csv');old=old[old.method=='GJ'].set_index('id').sort_index()
    assert cur.index.equals(old.index)
    delta=float(np.max(np.abs(cur.score-old.score)))
    assert delta<1e-10,f'E01 score discrepancy {delta}'
    assert np.array_equal(cur.prediction.to_numpy(),old.prediction.to_numpy())
    ids,_,_,_,_=data();scores=cur.loc[ids.id,'score'].to_numpy();aa=aucs(ids,scores,np.ones(len(ids),bool))
    fm=np.mean([json.loads((ROOT/'tasks'/f'GJ_fixed_LR_outer{of}'/'result.json').read_text())['macro_AUC'] for of in range(5)])
    assert abs(aa['macro_AUC']-.984113892)<1e-9 and abs(fm-.984026145)<1e-9
    dump(ROOT/'E01_reproduction_check.json',{'status':'PASSED','max_absolute_score_difference':delta,'predictions_identical':True,'macro_AUC':aa['macro_AUC'],'fold_mean_macro_AUC':fm})
def main():
    t=time.time();verify()
    for of in range(5):task(('GJ_fixed_LR','GJ_fixed_LR',20261014,of))
    baseline_check();print('E01_REPRODUCTION_PASSED',flush=True)
    tasks=[(name,kind,seed,of) for name,kind,seed in specs() if name!='GJ_fixed_LR' for of in range(5)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(task,s):s for s in tasks}
        for future in as_completed(jobs):
            result=future.result();print('DONE',result['method'],result['outer_fold'],flush=True)
    dump(ROOT/'training_summary.json',{'status':'COMPLETE','task_count':60,'wall_seconds':time.time()-t,'detector_forwards':0,'VAE_calls':0,'GPU_used':False,'failures':0,'full_development_refit':False,'note':'outer and all inner models saved; optional full development refit omitted to avoid ambiguous deployment calibration'})
    print('TRAINING_COMPLETE',time.time()-t,flush=True)
if __name__=='__main__':main()
