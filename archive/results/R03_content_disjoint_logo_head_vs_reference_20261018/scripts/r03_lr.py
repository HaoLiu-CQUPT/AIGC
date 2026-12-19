import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,joblib
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from r03_common import *
def task(spec):
    target,det,name,of=spec;t0=time.time();out=taskdir(target,det,name,of,True);out.mkdir(parents=True,exist_ok=False)
    ids,folds,early,H,outer=data(det);X=score_features(det,H,ids)[name];y=ids.label.to_numpy(int);n=len(ids);tr,va,inn,parts=split(ids,folds,early,outer,target,of);families=[g for g in FAMILIES if g!=target];raw=name=='B0_raw';candidate={};objective={};grid=[];ledger=[]
    def fit(ft,c,path,phase,inf):
        assert not Path(str(path)+'.started.json').exists();context={'target':target,'detector':det,'method':name,'seed':20261014,'outer_fold':of,'inner_fold':inf,'phase':phase,'C':c}
        dump(str(path)+'.started.json',context);start=time.time();m=Pipeline([('scaler',StandardScaler()),('lr',LogisticRegression(C=c,class_weight='balanced',penalty='l2',solver='liblinear',max_iter=5000,random_state=20261014))]).fit(X[ft],y[ft]);joblib.dump(m,path);s=m.decision_function(X);assert np.isfinite(s).all()
        np.savez_compressed(str(path)+'.predictions.npz',id=ids.id.to_numpy(str),base_id=ids.base_id.to_numpy(str),score=s,train_mask=ft,model_sha256=np.array(sha(path)))
        meta={**context,'fit_seconds':time.time()-start,'train_images':int(ft.sum()),'train_base_ids':int(ids.base_id[ft].nunique()),'parameter_count':X.shape[1]+1,'model':str(path.relative_to(ROOT)),'config_sha256':sha(ROOT/'config.json'),'features_sha256':sha(SOURCE/det/'features.npy'),'source_manifest_sha256':sha(SOURCE/det/'feature_manifest.csv'),'model_sha256':sha(path),'n_iter':m['lr'].n_iter_.tolist(),'status':'COMPLETE'}
        assert not (ids.group[ft]==target).any();dump(str(path)+'.json',meta);ledger.append(meta);return s
    if raw:inscore=X.copy();score=X.copy();selected=None;source='read-only R01 direct frozen detector logit; no model fit'
    else:
        for c in CONFIG['old_C_grid']:
            s=np.full(n,np.nan);vals=[]
            for inf,(_,_,ft,iv) in enumerate(parts):
                full=fit(ft,c,out/f'C{c}_inner{inf}.joblib','inner_candidate',inf);s[iv]=full[iv];a=aucs(ids,full,iv,families);ta=aucs(ids,full,ft,families);vals.append(a['macro_AUC']);grid.append({'target':target,'detector':det,'method':name,'outer_fold':of,'inner_fold':inf,'C':c,**a,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-a['macro_AUC']})
            candidate[c]=s;objective[c]=float(np.mean(vals))
        selected=max(CONFIG['old_C_grid'],key=lambda c:(objective[c],-c));inscore=candidate[selected];score=fit(tr,selected,out/'outer_model.joblib','outer_refit',-1);source=str(out/'outer_model.joblib')
    th=threshold(inscore[tr&(y==0)]);inner=ids.loc[tr,['id','base_id','group','label']].copy();inner['target']=target;inner['detector']=det;inner['method']=name;inner['seed']=20261014;inner['outer_fold']=of;inner['inner_fold']=inn[tr];inner['score']=inscore[tr];inner['probability']=expit(inscore[tr]);inner['selected_C']=selected;inner['model_source']=[str(out/f'C{selected}_inner{k}.joblib') if not raw else source for k in inn[tr]];inner.to_csv(out/'inner_oof_predictions.csv.gz',index=False)
    p=ids.loc[va,['id','base_id','group','label']].copy();p['target']=target;p['detector']=det;p['method']=name;p['seed']=20261014;p['outer_fold']=of;p['score']=score[va];p['probability']=expit(score[va]);p['threshold']=th;p['prediction']=(score[va]>th).astype(int);p['correct']=(p.prediction==p.label).astype(int);p['model_source']=source;p.to_csv(out/'outer_predictions.csv',index=False)
    a=aucs(ids,score,va,[target]);ta=aucs(ids,score,tr,families);r={'target':target,'detector':det,'method':name,'seed':20261014,'outer_fold':of,'selected_C':selected,'C_inner_objectives':objective,'threshold':th,'threshold_source':'own selected-C four inner OOF Real, reused candidates without extra refit' if not raw else 'task outer-training Real direct frozen scores','calibration_Real_n':int((tr&(y==0)).sum()),'calibration_FP':int((inscore[tr&(y==0)]>th).sum()),'score_definition':'direct archived detector logit' if raw else 'LR decision_function','parameter_count':0 if raw else X.shape[1]+1,'AUC':a['macro_AUC'],'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-a['macro_AUC'],'task_wall_seconds':time.time()-t0}
    dump(out/'result.json',r);pd.DataFrame(ledger).to_csv(out/'fit_ledger.csv',index=False);pd.DataFrame(grid).to_csv(out/'inner_grid.csv',index=False);print('LR_COMPLETE',target,det,name,of,'fits',len(ledger),flush=True);return r
def main():
    check_lock();t=time.time();tasks=[(g,d,name,of) for g in FAMILIES for d in DETECTORS for name in ['Hx_LR','Old_Cfull_R_tuned','B0_raw'] for of in range(5)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        fs=[pool.submit(task,s) for s in tasks]
        for f in as_completed(fs):f.result()
    ledger=pd.concat([read(p) for p in (ROOT/'score_models').rglob('fit_ledger.csv') if p.stat().st_size>5],ignore_index=True);assert len(ledger)==1890;ledger.to_csv(ROOT/'LR_fit_ledger.csv',index=False)
    grid=pd.concat([read(p) for p in (ROOT/'score_models').rglob('inner_grid.csv') if p.stat().st_size>5],ignore_index=True);assert len(grid)==1800;grid.to_csv(ROOT/'LR_inner_grid.csv',index=False)
    dump(ROOT/'LR_summary.json',{'status':'COMPLETE','fits':1890,'each_method_fits':945,'inner_candidates':1800,'outer_refits':90,'wall_seconds':time.time()-t,'deterministic_seed':20261014,'independent_seed_replicates':False,'selected_candidate_models_reused':True})
if __name__=='__main__':main()
