"""Independent saved-score recomputation; never chooses checkpoints or thresholds."""
from r07_common import *
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,confusion_matrix
MEASURES=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1'];COUNTS=['N','real_n','fake_n','TN','FP','FN','TP']

def recompute(y,s):
    assert np.isfinite(s).all();pred=s>0;tn,fp,fn,tp=[int(x) for x in confusion_matrix(y,pred,labels=[0,1]).ravel()]
    tnr=tn/(tn+fp);tpr=tp/(fn+tp)
    return dict(N=len(y),real_n=tn+fp,fake_n=fn+tp,TN=tn,FP=fp,FN=fn,TP=tp,AUC=float(roc_auc_score(y,s)),ACC=(tn+tp)/len(y),BACC=(tnr+tpr)/2,TNR=tnr,TPR=tpr,FPR=fp/(tn+fp),precision=tp/(tp+fp) if tp+fp else float('nan'),F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else float('nan'))

def main():
    lock();checks=[]
    import torch
    for det in CFG['detectors']:
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                p=ROOT/'tasks'/det/f'{variant}_seed{seed}';r=json.loads((p/'result.json').read_text());h=pd.read_csv(p/'history.csv')
                if variant=='r05_legacy_bce':chosen=h.sort_values(['validation_BCE','epoch']).iloc[0]
                else:
                    h['bacc_numerator']=h.validation_TN*h.validation_fake_n+h.validation_TP*h.validation_real_n
                    chosen=h.sort_values(['bacc_numerator','validation_BCE','epoch'],ascending=[False,True,True]).iloc[0]
                selection=r['primary_selection'];assert int(chosen.epoch)==r['selections'][selection]['epoch']
                assert len(h)==r['epochs_executed'] and int(h.optimizer_steps.iloc[-1])==r['optimizer_steps']
                assert int(h.images_seen.iloc[-1])==r['epochs_executed']*r['train_images']
                saved=torch.load(p/f'best_{selection}.pt',map_location='cpu');assert saved['epoch']==int(chosen.epoch)
                assert sha(p/f'best_{selection}.pt')==r['selections'][selection]['model_sha256']
                checks.append(dict(detector=det,variant=variant,seed=seed,selection=selection,epoch=int(chosen.epoch),history_verified=True))
    rows_checked=0;delta_checked=0
    for scope in ['development','external']:
        rr=rows(ROOT/(scope+'_manifest.jsonl'));y=np.array([r['label'] for r in rr]);g=np.array([r.get('generator','DDA_validation') for r in rr])
        valid=np.load(ROOT/('common_valid.npy' if scope=='development' else 'external_common_valid.npy'))
        if scope=='development':valid&=np.array([r['role']=='validation' for r in rr])
        assert set(y[valid])=={0,1}
        for det in CFG['detectors']:
            folder=ROOT/(scope+'_evaluation')/det;table=pd.read_csv(folder/'metrics.csv');lookup={}
            for c in json.loads((folder/'conditions.json').read_text()):
                p=ROOT/c['score_path'];assert sha(p)==c['score_sha256'];score=np.load(p);computed={}
                for group in ['ALL',*sorted(set(g[valid]))]:
                    mask=valid if group=='ALL' else valid&(g==group);computed[group]=recompute(y[mask],score[mask])
                computed['MACRO']={k:float(np.mean([v[k] for key,v in computed.items() if key!='ALL'])) for k in MEASURES}
                for group,values in computed.items():
                    actual=table[(table.method==c['method'])&(table.seed==c['seed'])&(table.group==group)];assert len(actual)==1;actual=actual.iloc[0]
                    assert actual.threshold_logit==0 and actual.operating_point=='fixed_probability_0.5'
                    for k,value in values.items():
                        assert np.isclose(value,actual[k],rtol=1e-10,atol=1e-10,equal_nan=True),(scope,det,c['method'],group,k,value,actual[k])
                    if group=='MACRO':assert actual[COUNTS].isna().all()
                    lookup[c['method'],c['seed'],group]=values;rows_checked+=1
            for _,row in pd.read_csv(folder/'paired_differences.csv').iterrows():
                a=lookup[row.method,int(row.seed),row.group];b=lookup[row.reference,0 if row.reference=='native_full' else int(row.seed),row.group]
                for key in a:assert np.isclose(row['delta_'+key],a[key]-b[key],atol=1e-10,rtol=1e-10,equal_nan=True)
                delta_checked+=1
    dump(ROOT/'review.json',dict(status='PASSED',task_selections=checks,metric_rows_recomputed=rows_checked,paired_rows_verified=delta_checked,strict_probability_threshold=.5,strict_logit_threshold=0,same_valid_samples_all_conditions=True,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print('REVIEW_PASSED',rows_checked,delta_checked,flush=True)
if __name__=='__main__':main()
