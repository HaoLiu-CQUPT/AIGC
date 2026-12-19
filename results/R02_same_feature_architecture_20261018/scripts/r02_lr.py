import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,joblib
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from r02_common import *
def main():
    check_lock();t0=time.time();outs=[];inners=[];results=[];grid=[];ledger=[]
    for det in DETECTORS:
        ids,folds,early,H,outer=data(det);X=H[:,0,:];y=ids.label.to_numpy(int);bases=ids.base_id.to_numpy();n=len(ids)
        for of in range(5):
            out=ROOT/'score_models'/det/f'Hx_LR_outer{of}';out.mkdir(parents=True,exist_ok=False);tr=outer!=of;va=~tr;inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if tr[i] else -1 for i,b in enumerate(bases)])
            candidate={};objective={}
            def fit(ft,c,path,phase,inf):
                start=time.time();m=Pipeline([('scaler',StandardScaler()),('lr',LogisticRegression(C=c,class_weight='balanced',penalty='l2',solver='liblinear',max_iter=5000,random_state=20261014))]).fit(X[ft],y[ft]);joblib.dump(m,path);s=m.decision_function(X);assert np.array_equal(s,joblib.load(path).decision_function(X))
                np.savez_compressed(str(path)+'.predictions.npz',id=ids.id.to_numpy(str),score=s,train_mask=ft,model_sha256=np.array(sha(path)))
                meta={'detector':det,'method':'Hx_LR','outer_fold':of,'inner_fold':inf,'phase':phase,'C':c,'fit_seconds':time.time()-start,'train_images':int(ft.sum()),'train_base_ids':int(ids.base_id[ft].nunique()),'parameter_count':X.shape[1]+1,'model':str(path.relative_to(ROOT)),'reload_exact':True}
                dump(str(path)+'.json',meta);ledger.append(meta);return s
            for c in CONFIG['old_C_grid']:
                s=np.full(n,np.nan);vals=[]
                for inf in range(4):
                    ft=tr&(inn!=inf);iv=tr&(inn==inf);score=fit(ft,c,out/f'C{c}_inner{inf}.joblib','inner_candidate',inf);s[iv]=score[iv];a=aucs(ids,score,iv);ta=aucs(ids,score,ft);vals.append(a['macro_AUC']);grid.append({'detector':det,'outer_fold':of,'inner_fold':inf,'C':c,**a,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-a['macro_AUC']})
                candidate[c]=s;objective[c]=float(np.mean(vals))
            selected=max(CONFIG['old_C_grid'],key=lambda c:(objective[c],-c));inscore=candidate[selected];score=fit(tr,selected,out/'outer_model.joblib','outer_refit',None);th=threshold(inscore[tr&(y==0)])
            inner=ids.loc[tr,['id','base_id','group','label']].copy();inner['detector']=det;inner['method']='Hx_LR';inner['seed']=20261014;inner['outer_fold']=of;inner['inner_fold']=inn[tr];inner['score']=inscore[tr];inner['probability']=expit(inscore[tr]);inner['selected_C']=selected;inner['model_source']=[str(out/f'C{selected}_inner{k}.joblib') for k in inn[tr]];inner.to_csv(out/'inner_oof_predictions.csv.gz',index=False);inners.append(inner)
            p=ids.loc[va,['id','base_id','group','label']].copy();p['detector']=det;p['method']='Hx_LR';p['seed']=20261014;p['outer_fold']=of;p['score']=score[va];p['probability']=expit(score[va]);p['threshold']=th;p['prediction']=(score[va]>th).astype(int);p['correct']=(p.prediction==p.label).astype(int);p['model_source']=str(out/'outer_model.joblib');p.to_csv(out/'outer_predictions.csv',index=False);outs.append(p)
            a=aucs(ids,score,va);ta=aucs(ids,score,tr);r={'detector':det,'method':'Hx_LR','seed':20261014,'outer_fold':of,'selected_C':selected,'C_inner_objectives':objective,'threshold':th,'threshold_source':'own selected-C four inner OOF Real; no extra refits','calibration_Real_n':int((tr&(y==0)).sum()),'calibration_FP':int((inscore[tr&(y==0)]>th).sum()),'score_definition':'LR decision_function on single h_x','parameter_count':X.shape[1]+1,**a,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-a['macro_AUC']};dump(out/'result.json',r);results.append(r)
            print('LR_COMPLETE',det,of,'fits',len(ledger),flush=True)
    pd.concat(outs).to_csv(ROOT/'score_outer_predictions.csv',index=False);pd.concat(inners).to_csv(ROOT/'score_inner_oof_predictions.csv.gz',index=False);pd.DataFrame(grid).to_csv(ROOT/'LR_inner_grid.csv',index=False);pd.DataFrame(ledger).to_csv(ROOT/'LR_fit_ledger.csv',index=False);dump(ROOT/'LR_results.json',results);assert len(ledger)==315
    dump(ROOT/'LR_summary.json',{'status':'COMPLETE','fits':len(ledger),'wall_seconds':time.time()-t0,'deterministic_LR_seed':20261014,'selected_candidates_reused_for_OOF':True,'independent_seed_replicates':False})
if __name__=='__main__':main()
