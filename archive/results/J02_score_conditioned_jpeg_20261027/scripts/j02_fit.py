from j02_common import *
import numpy as np,joblib,warnings
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.exceptions import ConvergenceWarning

FEATURE_NAMES=['first95','tail95_40','strong80_40','bend','tail_TV']

def shape(z):
    return np.column_stack([z[:,1]-z[:,0],z[:,5]-z[:,1],z[:,5]-z[:,3],
        (z[:,5]-z[:,4])/20-(z[:,3]-z[:,1])/15,np.abs(np.diff(z[:,1:],axis=1)).sum(1)])

def makefeatures(z,affine):
    x=z[:,0:1];s=shape(z)
    residual=z[:,1:]-(x*affine[0][None,:]+affine[1][None,:])
    return dict(LR_zx=x,LR_shape=s,LR_zx_shape=np.column_stack([x,s]),
        LR_affine_residual=residual,LR_zx_all_delta=np.column_stack([x,z[:,1:]-x]))

def calibrate(v):
    v=np.sort(v);assert len(v)>0
    return float(v[len(v)-1-int(np.floor(.05*len(v)))])

def metric(y,s,t):
    y=np.asarray(y);p=np.asarray(s)>t
    tn=int(((y==0)&~p).sum());fp=int(((y==0)&p).sum());fn=int(((y==1)&~p).sum());tp=int(((y==1)&p).sum())
    nr=tn+fp;nf=fn+tp;tnr=tn/nr if nr else np.nan;tpr=tp/nf if nf else np.nan
    return dict(N=len(y),real_N=nr,fake_N=nf,AUC=roc_auc_score(y,s) if nr and nf else np.nan,
        ACC=(tn+tp)/len(y) if len(y) else np.nan,BACC=(tnr+tpr)/2,TNR=tnr,TPR=tpr,FPR=1-tnr,
        precision=tp/(tp+fp) if tp+fp else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,TN=tn,FP=fp,FN=fn,TP=tp)

def getj01():
    rr=rows(J01/'sample_manifest.jsonl');valid=np.ones(len(rr),bool);zs={};deps=[]
    for det in DETS:
        p=J01/'features'/det/'logits.npy';meta=json.loads((p.parent/'completion.json').read_text())
        assert sha(p)==meta['logits_sha256'];z=np.load(p).astype(float);zs[det]=z
        valid&=np.load(p.parent/'valid.npy')&np.isfinite(z).all(1)
        deps.append(dict(path=str(p),sha256=sha(p),rows=len(z)))
    writecsv(ROOT/'readonly_logit_dependencies.csv',deps)
    return rr,zs,valid

def main():
    checklock();start=time.time();status('FIT_DEVELOPMENT')
    rr,zs,valid=getj01();y=np.array([r['label'] for r in rr]);sp=np.array([r['split'] for r in rr]);comp=np.array([r['component_id'] for r in rr])
    roles=np.full(len(rr),'external',object)
    for i,r in enumerate(rr):
        if sp[i]=='development':
            k=int(hashlib.sha256(('J02-20261027|'+r['component_id']).encode()).hexdigest()[:8],16)%100
            roles[i]='fit' if k<60 else 'validation' if k<80 else 'calibration'
    writecsv(ROOT/'development_split.csv',[dict(id=r['id'],component_id=r['component_id'],label=r['label'],generator=r['generator'],role=roles[i],valid=bool(valid[i])) for i,r in enumerate(rr) if sp[i]=='development'])
    summary=[];validation=[];shrink=[];catalog=[]
    for det in DETS:
        z=zs[det];fit=valid&(roles=='fit');cal=valid&(roles=='calibration')
        design=np.column_stack([z[fit,0],np.ones(fit.sum())]);coef=np.linalg.lstsq(design,z[fit,1:],rcond=None)[0]
        origin=(z[fit,0,None]*z[fit,1:]).sum(0)/np.square(z[fit,0]).sum()
        fx=makefeatures(z,coef);models={};thresholds={'native_aligned':calibrate(z[cal&(y==0),0])}
        for j,q in enumerate(QS[1:]):shrink.append(dict(detector=det,q=q,a=float(coef[0,j]),b=float(coef[1,j]),a_without_intercept=float(origin[j]),within_zero_one=bool(0<coef[0,j]<1),source='fit groups, labels unused'))
        signals=np.column_stack([z[:,1]-z[:,0],z[:,5]-z[:,0],shape(z)[:,1],shape(z)[:,3],fx['LR_affine_residual'][:,4]])
        directions=np.array([1 if roc_auc_score(y[fit],signals[fit,j])>=.5 else -1 for j in range(signals.shape[1])])
        for name,x in fx.items():
            scaler=StandardScaler().fit(x[fit]);xx=scaler.transform(x)
            model=LogisticRegression(C=CONFIG['lr_C'],class_weight='balanced',solver='lbfgs',max_iter=CONFIG['lr_max_iter'],tol=1e-8,random_state=CONFIG['seed'])
            t0=time.time()
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always');model.fit(xx[fit],y[fit])
            s=model.decision_function(xx);thresholds[name]=calibrate(s[cal&(y==0)])
            models[name]=(scaler,model)
            classw=np.array([fit.sum()/(2*((y[fit])==c).sum()) for c in [0,1]])
            for role in ['fit','validation','calibration']:
                ix=valid&(roles==role);p=model.predict_proba(xx[ix])[:,1]
                validation.append(dict(detector=det,method=name,split=role,threshold=thresholds[name],loss=log_loss(y[ix],p,sample_weight=classw[y[ix]],labels=[0,1]),**metric(y[ix],s[ix],thresholds[name])))
            summary.append(dict(detector=det,method=name,train_images=int(fit.sum()),train_groups=len(set(comp[fit])),validation_images=int((valid&(roles=='validation')).sum()),calibration_images=int(cal.sum()),calibration_real=int((cal&(y==0)).sum()),parameters=x.shape[1]+1,loss='fit-class-balanced binary log-loss + L2/C using sklearn lbfgs objective',C=1.,optimizer='L-BFGS via sklearn',learning_rate='line search; no fixed LR',schedule='none',weight_decay='L2 via C=1',batch_size='full batch',seed=CONFIG['seed'],max_iterations=2000,actual_iterations=int(model.n_iter_[0]),epochs='not applicable: linear convex probe, no A/B',selection='none; fixed configuration',early_stopping='none; numerical gradient convergence',converged=not any(isinstance(w.message,ConvergenceWarning) for w in ws),seconds=time.time()-t0,coefficients=model.coef_.tolist(),intercept=model.intercept_.tolist()))
        # Full native view has no old-development cache: preserve R05 threshold source explicitly.
        old=json.loads((R05/f'native_calibration_{det}.json').read_text())
        full=next(r for r in old if r.get('raw_slot')==3)
        thresholds['native_full']=float(full['threshold'])
        payload=dict(detector=det,affine=coef,origin=origin,models=models,thresholds=thresholds,directions=directions,
            zx_std=float(z[fit,0].std()),zx_quantiles=np.quantile(z[fit,0],np.linspace(0,1,21)),
            threshold_sources={**{k:'J02 held-out calibration Real; strict >; target empirical FPR <=5%' for k in thresholds if k!='native_full'},'native_full':'R05 independent DDA calibration Real, native full; auxiliary source differs'},
            fit_ids=[rr[i]['id'] for i in np.flatnonzero(fit)])
        out=ROOT/'models'/det;out.mkdir(parents=True,exist_ok=True);joblib.dump(payload,out/'probes.joblib')
        dump(out/'metadata.json',dict(detector=det,thresholds=thresholds,threshold_sources=payload['threshold_sources'],directions=directions.tolist(),shape_features=FEATURE_NAMES,affine=coef.tolist(),zx_std=payload['zx_std'],model_sha256=sha(out/'probes.joblib')))
        catalog.append(dict(detector=det,path=str(out/'probes.joblib'),sha256=sha(out/'probes.joblib')))
    writecsv(ROOT/'training_details.csv',summary);writecsv(ROOT/'development_metrics.csv',validation);writecsv(ROOT/'shrinkage_fit.csv',shrink)
    counts=[dict(role=role,images=int((valid&(roles==role)).sum()),groups=len(set(comp[valid&(roles==role)])),real=int((valid&(roles==role)&(y==0)).sum()),fake=int((valid&(roles==role)&(y==1)).sum())) for role in ['fit','validation','calibration']]
    dump(ROOT/'fit_freeze.json',dict(status='FROZEN',catalog=catalog,development_counts=counts,seconds=time.time()-start,GenImage_scores_read=False,test_selection=False,A_B_trainable_parameters=0,probe_count=len(summary),code_lock_sha256=sha(ROOT/'code_lock.json')))
    print('FIT_FROZEN',counts,flush=True)

if __name__=='__main__':main()
