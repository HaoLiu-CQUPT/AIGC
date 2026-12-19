"""Server-side audit using saved per-image scores, independent count implementation."""
from r07_common import *
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
M=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1'];C=['N','real_n','fake_n','TN','FP','FN','TP']

def calculate(y,s):
    assert np.isfinite(s).all();p=s>0
    tn=int(((y==0)&~p).sum());fp=int(((y==0)&p).sum());fn=int(((y==1)&~p).sum());tp=int(((y==1)&p).sum());nr=tn+fp;nf=tp+fn
    return dict(N=len(y),real_n=nr,fake_n=nf,TN=tn,FP=fp,FN=fn,TP=tp,AUC=float(roc_auc_score(y,s)) if nr and nf else np.nan,ACC=(tn+tp)/len(y) if len(y) else np.nan,BACC=(tn/nr+tp/nf)/2 if nr and nf else np.nan,TNR=tn/nr if nr else np.nan,TPR=tp/nf if nf else np.nan,FPR=fp/nr if nr else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)

def main():
    lock();rr=rows(ROOT/'data_manifest.jsonl');y=np.array([r['label'] for r in rr]);gen=np.array([r['generator'] for r in rr]);basevalid=np.load(ROOT/'common_valid.npy');isgen='genimage' in CFG
    scopes={'official_full':basevalid}
    if isgen:
        scopes={k:basevalid&np.load(ROOT/'scope_masks'/f'{k}.npy') for k in CFG['evaluation_scopes']}
    f=pd.read_csv(ROOT/'per_seed_generator_metrics.csv',float_precision='round_trip');df=pd.read_csv(ROOT/'paired_differences.csv',float_precision='round_trip');checked=0;macros=0;lookup={}
    if not isgen:f['scope']='official_full'
    for (scope,det,method,seed),part in f.groupby(['scope','detector','method','seed']):
        path=ROOT/'external'/det/f'{method}_seed{int(seed)}_scores.npy'
        if path.exists():
            s=np.load(path);conditions=json.loads((ROOT/'external'/det/'conditions.json').read_text());matches=[c for c in conditions if c.get('method',c.get('variant'))==method and int(c['seed'])==int(seed)];assert len(matches)==1
            assert sha(path)==matches[0].get('score_sha256',matches[0].get('scores_sha256'))
        elif method.startswith('native'):
            ix=np.array([r['source_index'] for r in rr]);s=np.load(SOURCE/'features'/det/'raw_logits.npy',mmap_mode='r')[ix,3 if method=='native_full' else 0]
        elif method=='R05_frozen_old_framework':
            old=Path(CFG['old_framework'])/'external'/det;conditions=json.loads((old/'conditions.json').read_text());columns=[i for i,c in enumerate(conditions) if str(c['size'])=='50000' and int(c['seed'])==int(seed)];assert len(columns)==1
            ix=np.array([r['source_index'] for r in rr]);s=np.load(old/'selected_model_scores.npy',mmap_mode='r')[ix,columns[0]]
        else:raise AssertionError((det,method,seed,'missing saved scores'))
        for _,r in part.iterrows():
            if r['group']=='MACRO':continue
            mask=scopes[scope] if r['group']=='ALL' else scopes[scope]&(gen==r['group']);m=calculate(y[mask],s[mask])
            for k in C:assert int(r[k])==m[k],(scope,det,method,seed,k)
            for k in M:assert np.isclose(r[k],m[k],atol=2e-12,rtol=2e-12,equal_nan=True),(scope,det,method,seed,k)
            lookup[scope,det,method,int(seed),r['group']]=m;checked+=1
        sub=part[~part['group'].isin(['ALL','MACRO'])];macro=part[part['group']=='MACRO']
        assert len(macro)==1
        r=macro.iloc[0]
        for k in M:assert np.isclose(r[k],sub[k].mean(),atol=2e-12,rtol=2e-12,equal_nan=True)
        lookup[scope,det,method,int(seed),'MACRO']={k:float(r[k]) for k in M};macros+=1
        allrow=part[part['group']=='ALL'].iloc[0]
        for k in C:assert int(allrow[k])==int(sub[k].sum()),(k,'generator sums')
    for _,r in df.iterrows():
        scope=r.get('scope','official_full');current=lookup[scope,r.detector,r.method,int(r.seed),r['group']]
        ref='single_j80' if r.reference.startswith('single_j80') else r.reference
        b=lookup[scope,r.detector,ref,0 if ref.startswith('native') else int(r.seed),r['group']]
        for k in M:assert np.isclose(r['delta_'+k],current[k]-b[k],atol=2e-12,rtol=2e-12,equal_nan=True)
    if isgen:
        for item in json.loads((ROOT/'selected_checkpoint_catalog.json').read_text()):
            for key,hkey in [('checkpoint','model_sha256'),('scaler','scaler_sha256'),('training_result','training_result_sha256')]:assert sha(item[key])==item[hkey]
    else:
        sample=json.loads((ROOT/'sample_lock.json').read_text());assert sha(ROOT/'selected_checkpoint_catalog.json')==sample['checkpoint_catalog_sha256']
        for item in json.loads((ROOT/'selected_checkpoint_catalog.json').read_text()):
            assert sha(item['checkpoint'])==item['model_sha256'] and sha(item['scaler'])==item['scaler_sha256']
    dump(ROOT/'review.json',dict(status='PASSED',nonmacro_rows_recomputed=checked,macro_rows_verified=macros,delta_rows_verified=len(df),strict_threshold_zero=True,all_counts_exact=True,code_lock_verified=True))
    completion=json.loads((ROOT/'completion.json').read_text());completion['review']='PASSED';dump(ROOT/'completion.json',completion)
    print('INDEPENDENT_REVIEW_PASSED',checked,macros,len(df),flush=True)
if __name__=='__main__':main()
