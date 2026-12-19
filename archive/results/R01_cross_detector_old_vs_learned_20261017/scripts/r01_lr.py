import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,joblib
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from r01_common import *
def features(det):
    ids=read(F/'development_ids.csv');m=read(ROOT/det/'feature_manifest.csv')
    z=m.pivot(index='id',columns='branch',values='logit').loc[ids.id,CONFIG['branches']].to_numpy(float)
    s=m.pivot(index='id',columns='branch',values='sigmoid').loc[ids.id,CONFIG['branches']].to_numpy(float)
    x,j,r,jr=z.T;sx,sj,sr,sjr=s.T
    X={'B0_raw':x,'B0_sigmoid':sx,'B0_LR':x[:,None],'BJ':np.c_[x,j-x],'GR':np.c_[x,j-x,r-j],'BJR':np.c_[x,j-x,jr-j]};diags=[]
    for ref,st in [('R',sr),('JR',sjr)]:
        den=st-sj;ratio=(sx-sj)/(den+1e-8)
        a=np.c_[sx,sj-sx,den,ratio,((sj<sx)&(sx<st)).astype(int),np.minimum(sx-sj,st-sx)]
        assert np.isfinite(a).all();X['Old_Cfull_'+ref+'_fixed']=a;X['Old_Cfull_'+ref+'_tuned']=a
        frame=ids[['id','base_id','group','label']].copy()
        for i,k in enumerate(['s_x','delta_J','delta_T','rho','order','margin']):frame[k]=a[:,i]
        frame.to_csv(ROOT/det/('old_features_'+ref+'.csv'),index=False)
        for g in ['All','Real']+FAMILIES:
            ix=np.ones(len(ids),bool) if g=='All' else ids.group.to_numpy()==g
            diags.append({'detector':det,'reference':ref,'group':g,'n':int(ix.sum()),'abs_den_lt_1e_6':int((abs(den[ix])<1e-6).sum()),'abs_den_plus_eps_lt_1e_6':int((abs(den[ix]+1e-8)<1e-6).sum()),'abs_rho_gt_1000':int((abs(ratio[ix])>1000).sum()),'max_abs_rho':float(abs(ratio[ix]).max()),'sigmoid_exact_zero':int((s[ix]==0).sum()),'sigmoid_exact_one':int((s[ix]==1).sum()),'formula_unchanged':True})
    return ids,X,diags
def estimator(c):return Pipeline([('scaler',StandardScaler()),('lr',LogisticRegression(C=c,class_weight='balanced',penalty='l2',solver='liblinear',max_iter=5000,random_state=20261014))])
def fit(X,y,tr,c,path):
    t=time.time();model=estimator(c).fit(X[tr],y[tr]);joblib.dump(model,path)
    reload=joblib.load(path);s=model.decision_function(X);assert np.array_equal(s,reload.decision_function(X))
    dump(str(path)+'.json',{'C':c,'train_indices':np.flatnonzero(tr).tolist(),'train_images':int(tr.sum()),'score_definition':'LR decision_function; not detector logit','parameter_count':int(X.shape[1]+1),'scaler_mean':model['scaler'].mean_.tolist(),'scaler_scale':model['scaler'].scale_.tolist(),'coefficients':model['lr'].coef_.tolist(),'intercept':model['lr'].intercept_.tolist(),'fit_seconds':time.time()-t,'n_iter':model['lr'].n_iter_.tolist(),'reload_exact':True})
    return s,model
def main():
    check_lock();t0=time.time();folds=read(F/'group_folds.csv').set_index('base_id');outs=[];inners=[];results=[];grid=[];diags=[];fits=0
    for det in DETECTORS:
        ids,X,ds=features(det);diags.extend(ds);n=len(ids);y=ids.label.to_numpy(int);bases=ids.base_id.to_numpy();outer=folds.loc[bases,'outer_fold'].to_numpy(int)
        for name,xx in X.items():
            for of in range(5):
                out=ROOT/'score_models'/det/f'{name}_outer{of}';out.mkdir(parents=True,exist_ok=True)
                tr=outer!=of;va=~tr;inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if tr[i] else -1 for i,b in enumerate(bases)]);assert set(bases[tr]).isdisjoint(bases[va])
                raw=name in ['B0_raw','B0_sigmoid'];cs=CONFIG['old_C_grid'] if name.endswith('_tuned') else [1.0];candidate={};cms={}
                if raw:
                    selected=None;inscore=xx.copy();score=xx.copy();source='direct frozen detector output; no fitted model'
                else:
                    for c in cs:
                        s=np.full(n,np.nan);vals=[];ms=[]
                        for inf in range(4):
                            ft=tr&(inn!=inf);iv=tr&(inn==inf);assert set(bases[ft]).isdisjoint(bases[iv]);path=out/f'C{c}_inner{inf}.joblib'
                            full,m=fit(xx,y,ft,c,path);fits+=1;s[iv]=full[iv];ms.append(str(path));a=aucs(ids,full,iv);ta=aucs(ids,full,ft)
                            vals.append(a['macro_AUC']);grid.append({'detector':det,'method':name,'outer_fold':of,'C':c,'inner_fold':inf,**a,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-a['macro_AUC']})
                            fr=ids.loc[tr,['id','base_id','group','label']].copy();fr['role']=np.where(ft[tr],'train','inner_validation');fr['score']=full[tr];fr['C']=c;fr['model_source']=str(path);fr.to_csv(out/f'C{c}_inner{inf}_all_predictions.csv.gz',index=False)
                        candidate[c]=s;cms[c]=np.mean(vals)
                    selected=max(cs,key=lambda c:(cms[c],-c));inscore=candidate[selected];score,m=fit(xx,y,tr,selected,out/'outer_model.joblib');fits+=1;source=str(out/'outer_model.joblib')
                th=threshold(inscore[tr&(y==0)]);a=aucs(ids,score,va);ta=aucs(ids,score,tr)
                inner=ids.loc[tr,['id','base_id','group','label']].copy();inner['detector']=det;inner['method']=name;inner['seed']=20261014;inner['outer_fold']=of;inner['inner_fold']=inn[tr];inner['score']=inscore[tr];inner['probability']=expit(inscore[tr]) if not raw else (inscore[tr] if name=='B0_sigmoid' else expit(inscore[tr]));inner['selected_C']=selected
                inner['model_source']=[str(out/f'C{selected}_inner{k}.joblib') if not raw else source for k in inn[tr]];inner.to_csv(out/'inner_oof_predictions.csv.gz',index=False);inners.append(inner)
                p=ids.loc[va,['id','base_id','group','label']].copy();p['detector']=det;p['method']=name;p['seed']=20261014;p['outer_fold']=of;p['score']=score[va];p['probability']=expit(score[va]) if not raw else (score[va] if name=='B0_sigmoid' else expit(score[va]));p['threshold']=th;p['prediction']=(score[va]>th).astype(int);p['correct']=(p.prediction==p.label).astype(int);p['model_source']=source;p.to_csv(out/'outer_predictions.csv',index=False);outs.append(p)
                trainpred=ids.loc[tr,['id','base_id','group','label']].copy();trainpred['score']=score[tr];trainpred['model_source']=source;trainpred.to_csv(out/'outer_train_predictions.csv.gz',index=False)
                r={'detector':det,'method':name,'seed':20261014,'outer_fold':of,'selected_C':selected,'C_inner_objectives':cms,'threshold':th,'threshold_source':'four inner OOF Real from outer training only; direct raw held-out scores for B0','calibration_Real_n':int((tr&(y==0)).sum()),'calibration_FP':int((inscore[tr&(y==0)]>th).sum()),'score_definition':'direct detector logit' if name=='B0_raw' else ('direct detector sigmoid' if name=='B0_sigmoid' else 'LR decision_function, not detector logit'),'parameter_count':0 if raw else xx.shape[1]+1,**a,'train_macro_AUC':ta['macro_AUC'],'train_validation_gap':ta['macro_AUC']-a['macro_AUC']}
                dump(out/'result.json',r);results.append(r)
            print('LR_COMPLETE',det,name,flush=True)
    pd.concat(outs,ignore_index=True).to_csv(ROOT/'score_outer_predictions.csv',index=False);pd.concat(inners,ignore_index=True).to_csv(ROOT/'score_inner_oof_predictions.csv.gz',index=False)
    pd.DataFrame(grid).to_csv(ROOT/'LR_inner_grid.csv',index=False);pd.DataFrame(diags).to_csv(ROOT/'old_feature_numeric_diagnostics.csv',index=False);dump(ROOT/'LR_results.json',results)
    dump(ROOT/'LR_summary.json',{'status':'COMPLETE','fits':fits,'wall_seconds':time.time()-t0,'deterministic_LR_seed':20261014,'seed_interpretation':'same deterministic LR reference paired against every learned seed; not three independent LR seeds','search_budget':'old tuned 5 C candidates; learned one fixed configuration','detector_forwards':0,'VAE_calls':0})
if __name__=='__main__':main()
