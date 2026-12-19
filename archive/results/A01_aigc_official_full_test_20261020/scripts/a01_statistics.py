"""Shared external-component paired bootstrap of fixed-model metric means."""
from common import *
import gzip,multiprocessing as mp
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
METRICS=['AUC','AP','ACC','bAcc','FPR','recall']
METHODS=['B0_raw_aligned','Hx_LR','S_X','S_J','S_V','S_R','D_R','B0_raw_full']
PAIRS=[('S_R','B0_raw_aligned'),('S_R','Hx_LR'),('S_R','S_X'),('S_R','S_J'),('S_R','D_R'),
       ('S_R','S_V'),('S_J','S_X'),('S_V','S_X'),('S_R','B0_raw_full')]

def weighted_batch(weights,labels,score,threshold,sort_info=None,ranking=None):
    """weights (replicates, rows); tie-aware weighted AUC/AP and fixed threshold metrics."""
    y=labels.astype(bool);pred=score>threshold
    total_real=weights[:,~y].sum(1,dtype=np.float64);total_fake=weights[:,y].sum(1,dtype=np.float64)
    real_fp=weights[:,(~y)&pred].sum(1,dtype=np.float64);fake_tp=weights[:,y&pred].sum(1,dtype=np.float64)
    with np.errstate(divide='ignore',invalid='ignore'):
        fpr=real_fp/total_real;recall=fake_tp/total_fake
        acc=(total_real-real_fp+fake_tp)/(total_real+total_fake);bacc=(1-fpr+recall)/2
    if ranking is not None:
        auc,ap=ranking[:,0],ranking[:,1]
    else:
        if sort_info is None:
            order=np.argsort(score,kind='stable');ordered=score[order];starts=np.r_[0,np.flatnonzero(np.diff(ordered)!=0)+1]
        else:order,starts=sort_info
        values=np.ascontiguousarray(weights[:,order],dtype=np.float64);label=y[order]
        positive=np.add.reduceat(values*label[None,:],starts,axis=1)
        negative=np.add.reduceat(values*(~label)[None,:],starts,axis=1)
        cnegative=np.cumsum(negative,axis=1)-negative*.5
        with np.errstate(divide='ignore',invalid='ignore'):
            auc=(positive*cnegative).sum(1)/(total_real*total_fake)
        pp=positive[:,::-1];nn=negative[:,::-1];cp=np.cumsum(pp,1);cn=np.cumsum(nn,1)
        precision=np.divide(cp,cp+cn,out=np.zeros_like(cp),where=(cp+cn)>0)
        with np.errstate(divide='ignore',invalid='ignore'):ap=(pp*precision).sum(1)/total_fake
    output=np.stack([auc,ap,acc,bacc,fpr,recall],axis=1)
    output[(total_real==0)|(total_fake==0)]=np.nan
    return output

def test_math():
    rng=np.random.default_rng(947);y=np.array([0,0,1,1,0,1,0,1]);s=np.array([0.,0.,1.,.2,.2,.2,-1.,3.]);w=rng.integers(1,4,(5,len(y)))
    out=weighted_batch(w,y,s,.2)
    for i in range(len(w)):
        assert abs(out[i,0]-roc_auc_score(y,s,sample_weight=w[i]))<1e-12
        assert abs(out[i,1]-average_precision_score(y,s,sample_weight=w[i]))<1e-12
        pred=s>.2;assert abs(out[i,2]-np.average(pred==y,weights=w[i]))<1e-12
    missing=weighted_batch(np.stack([y,1-y,np.zeros_like(y)]),y,s,.2)
    assert np.isnan(missing).all()
    reused=weighted_batch(w,y,s,.7,ranking=out[:,:2]);direct=weighted_batch(w,y,s,.7)
    assert np.allclose(reused,direct,atol=1e-12,rtol=0)
    return {'synthetic_weighted_tied_score_checks':True,'shared_native_ranking_reuse_checked':True,
            'missing_class_resamples_all_metrics_NaN':True,'atol':1e-12,'TEST_rows_used':0}

def initialize(det):
    global DATA,COND,SCORES,VALID,COMP,WEIGHTS,GROUPS,FOLDER
    DATA=records();FOLDER=ROOT/'statistics'/det
    COND=json.loads((ROOT/'predictions'/det/'conditions.json').read_text())
    SCORES=np.load(ROOT/'predictions'/det/'scores.npy',mmap_mode='r')
    VALID=np.load(ROOT/'features'/det/'main_valid.npy')
    order=np.load(ROOT/'bootstrap/component_order.npy',allow_pickle=False)
    comp=np.array([r['component_id'] for r in DATA]);COMP=np.searchsorted(order,comp)
    assert np.array_equal(order[COMP[VALID]],comp[VALID])
    # Invalid decode-only components are excluded from global resampling; main masks never use them.
    WEIGHTS=np.load(ROOT/'bootstrap/component_weights.npy',mmap_mode='r')
    GROUPS=sorted({r['generator'] for r in DATA})

def model_job(j):
    descriptor=COND[j];path=FOLDER/('model_%03d_bootstrap.npz'%j)
    point_path=FOLDER/('model_%03d_metrics.json'%j)
    if path.exists() and point_path.exists():return j
    rank_base=None;rank_point=None
    if descriptor['method']=='B0_raw_aligned':
        first=next(i for i,r in enumerate(COND) if r['method']=='B0_raw_aligned')
        if j!=first:
            base_path=FOLDER/('model_%03d_bootstrap.npz'%first);base_points=FOLDER/('model_%03d_metrics.json'%first)
            while not (base_path.exists() and base_points.exists()):time.sleep(.2)
            with np.load(base_path) as saved:rank_base=saved['metrics'][:,:,:2]
            rank_point=json.loads(base_points.read_text())
            assert np.array_equal(SCORES[:,first],SCORES[:,j],equal_nan=True)
    gen=np.array([r['generator'] for r in DATA]);labels=np.array([r['label'] for r in DATA]);score=np.asarray(SCORES[:,j])
    assert np.isfinite(score[VALID]).all()
    output=np.full((2000,len(GROUPS),len(METRICS)),np.nan);point=[];invalid=[]
    for g,name in enumerate(GROUPS):
        selected=np.flatnonzero(VALID&(gen==name));y=labels[selected];ss=score[selected];comp=COMP[selected]
        if len(selected) and len(np.unique(y))==2:
            point_ranking=np.array([[rank_point[g]['AUC'],rank_point[g]['AP']]]) if rank_point is not None else None
            value=weighted_batch(np.ones((1,len(selected))),y,ss,descriptor['threshold'],ranking=point_ranking)[0]
            if rank_base is None:
                assert abs(value[0]-roc_auc_score(y,ss))<1e-12
                assert abs(value[1]-average_precision_score(y,ss))<1e-12
            order=np.argsort(ss,kind='stable');starts=np.r_[0,np.flatnonzero(np.diff(ss[order])!=0)+1]
            for offset in range(0,2000,32):
                weights=np.ascontiguousarray(WEIGHTS[offset:min(offset+32,2000),comp])
                cached_rank=rank_base[offset:offset+len(weights),g,:] if rank_base is not None else None
                output[offset:offset+len(weights),g,:]=weighted_batch(weights,y,ss,descriptor['threshold'],(order,starts),cached_rank)
        else:value=np.full(len(METRICS),np.nan)
        pred=ss>descriptor['threshold'];nreal=int((y==0).sum());nfake=int((y==1).sum());fp=int(((y==0)&pred).sum());tp=int(((y==1)&pred).sum())
        p=fp/nreal if nreal else np.nan;zz=1.959963984540054
        center=(p+zz*zz/(2*nreal))/(1+zz*zz/nreal) if nreal else np.nan
        radius=zz*np.sqrt(p*(1-p)/nreal+zz*zz/(4*nreal*nreal))/(1+zz*zz/nreal) if nreal else np.nan
        entry={**descriptor,'generator':name,'nReal':nreal,'nFake':nfake,'Real_components':len(set(comp[y==0])),'Fake_components':len(set(comp[y==1])),
               'content_components':len(set(comp)),'FP':fp,'TP':tp,'FPR_Wilson_low_auxiliary':center-radius,'FPR_Wilson_high_auxiliary':center+radius,
               'invalid_bootstrap_two_classes':int((~np.isfinite(output[:,g,0])).sum())}
        for k,metric in enumerate(METRICS):
            entry[metric]=float(value[k]);entry[metric+'_low'],entry[metric+'_high']=map(float,np.nanquantile(output[:,g,k],[.025,.975]))
        point.append(entry)
    np.savez_compressed(path,metrics=output,metric_names=np.array(METRICS),generators=np.array(GROUPS),
         condition=np.array(descriptor['prediction_condition']),weights_sha256=np.array(json.loads((ROOT/'bootstrap/provenance.json').read_text())['weights_sha256']))
    dump(point_path,point)
    return j

def hierarchical_mean(values,conditions,method,seed=None):
    indices=[i for i,r in enumerate(conditions) if r['method']==method and (seed is None or r['seed']==seed)]
    seeds=sorted({conditions[i]['seed'] for i in indices})
    return np.mean([np.mean(values[[i for i in indices if conditions[i]['seed']==s]],axis=0) for s in seeds],axis=0)

def errors(det,conditions,score,valid,data):
    folder=ROOT/'statistics'/det;labels=np.array([r['label'] for r in data]);generators=np.array([r['generator'] for r in data]);summary=[]
    with gzip.open(folder/'error_transfer_ids.csv.gz','wt',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['id','component_id','generator','label','candidate','reference','transition']);writer.writeheader()
        for candidate,reference in PAIRS:
            for i,r in enumerate(conditions):
                if r['method']!=candidate:continue
                seed=r['seed'] if reference not in ['Hx_LR','B0_raw_aligned','B0_raw_full'] else (20261014 if reference=='Hx_LR' else 0)
                fold=r['outer_fold'] if reference!='B0_raw_full' else -1
                j,= [j for j,t in enumerate(conditions) if t['method']==reference and t['seed']==seed and t['outer_fold']==fold]
                reference_condition=conditions[j];good=(score[:,i]>r['threshold'])==labels;old=(score[:,j]>reference_condition['threshold'])==labels
                corrected=valid&good&(~old);new=valid&(~good)&old
                for name in sorted(set(generators)):
                    group=generators==name
                    summary.append({'detector':det,'generator':name,'candidate':r['prediction_condition'],'reference':reference_condition['prediction_condition'],
                         'corrected':int((corrected&group).sum()),'new_errors':int((new&group).sum()),'corrected_Real':int((corrected&group&(labels==0)).sum()),
                         'new_Real_FP':int((new&group&(labels==0)).sum()),'corrected_Fake':int((corrected&group&(labels==1)).sum()),'new_Fake_FN':int((new&group&(labels==1)).sum())})
                for transition,mask in [('corrected',corrected),('new_error',new)]:
                    for index in np.flatnonzero(mask):
                        d=data[index];writer.writerow({'id':d['id'],'component_id':d['component_id'],'generator':d['generator'],'label':d['label'],
                            'candidate':r['prediction_condition'],'reference':reference_condition['prediction_condition'],'transition':transition})
    csvwrite(folder/'error_transfers.csv',summary)

def main():
    started=time.time();det=sys.argv[1];folder=ROOT/'statistics'/det;folder.mkdir(parents=True,exist_ok=True)
    dump(folder/'math_validation.json',test_math())
    conditions=json.loads((ROOT/'predictions'/det/'conditions.json').read_text())
    with mp.get_context('fork').Pool(8,initializer=initialize,initargs=(det,)) as pool:
        for count,j in enumerate(pool.imap(model_job,range(len(conditions)))):
            print('BOOTSTRAP_MODEL',det,count+1,len(conditions),flush=True)
    model_rows=[];arrays=[]
    for j in range(len(conditions)):
        model_rows.extend(json.loads((folder/('model_%03d_metrics.json'%j)).read_text()))
        with np.load(folder/('model_%03d_bootstrap.npz'%j)) as a:arrays.append(a['metrics']);groups=list(a['generators'])
    cube=np.stack(arrays);point=np.array([[[r[m] for m in METRICS] for r in model_rows[j*len(groups):(j+1)*len(groups)]] for j in range(len(conditions))])
    csvwrite(folder/'per_model_generator_metrics.csv',model_rows)
    method_boot=[];method_points=[];method_rows=[];seed_rows=[];pair_rows=[]
    for method in METHODS:
        boot=hierarchical_mean(cube,conditions,method);values=hierarchical_mean(point,conditions,method)
        method_boot.append(boot);method_points.append(values)
        model_indices=[i for i,r in enumerate(conditions) if r['method']==method]
        for g,name in enumerate(groups):
            original=model_rows[model_indices[0]*len(groups)+g]
            row={'detector':det,'method':method,'generator':name,**{k:original[k] for k in ['nReal','nFake','Real_components','Fake_components','content_components']},
                 'FP_model_mean':float(np.mean([model_rows[i*len(groups)+g]['FP'] for i in model_indices])),
                 'TP_model_mean':float(np.mean([model_rows[i*len(groups)+g]['TP'] for i in model_indices]))}
            for k,metric in enumerate(METRICS):
                row[metric]=float(values[g,k]);row[metric+'_low'],row[metric+'_high']=map(float,np.nanquantile(boot[:,g,k],[.025,.975]))
                row[metric+'_invalid_bootstrap']=int((~np.isfinite(boot[:,g,k])).sum())
            method_rows.append(row)
        for seed in sorted({conditions[i]['seed'] for i in model_indices}):
            ss=hierarchical_mean(point,conditions,method,seed);seed_rows.append({'detector':det,'method':method,'seed':seed,
                **{'macro_'+m:float(ss[:,k].mean()) for k,m in enumerate(METRICS)},'worst_group_AUC':float(ss[:,0].min())})
        for subset,keep in [('macro',np.ones(len(groups),bool)),('macro_excluding_ProGAN',np.array([g.lower()!='progan' for g in groups]))]:
            row={'detector':det,'method':method,'generator':subset,'nReal':sum(model_rows[model_indices[0]*len(groups)+g]['nReal'] for g in np.flatnonzero(keep)),
                 'nFake':sum(model_rows[model_indices[0]*len(groups)+g]['nFake'] for g in np.flatnonzero(keep))}
            for k,metric in enumerate(METRICS):
                distribution=boot[:,keep,k].mean(1);row[metric]=float(values[keep,k].mean())
                row[metric+'_low'],row[metric+'_high']=map(float,np.nanquantile(distribution,[.025,.975]))
                row[metric+'_invalid_bootstrap']=int((~np.isfinite(distribution)).sum())
            row['worst_group_AUC']=float(values[keep,0].min());row['worst_group']=np.array(groups)[keep][np.argmin(values[keep,0])]
            row['worst_group_AUC_low'],row['worst_group_AUC_high']=map(float,np.nanquantile(boot[:,keep,0].min(1),[.025,.975]))
            per_model_worst=np.min(point[:,keep,0],axis=1)
            row['mean_of_per_model_worst_AUC']=float(hierarchical_mean(per_model_worst,conditions,method))
            per_model_worst_boot=np.min(cube[:,:,keep,0],axis=2)
            row['mean_of_per_model_worst_AUC_low'],row['mean_of_per_model_worst_AUC_high']=map(float,np.nanquantile(hierarchical_mean(per_model_worst_boot,conditions,method),[.025,.975]))
            method_rows.append(row)
    method_boot=np.stack(method_boot);method_points=np.stack(method_points)
    for a,b in PAIRS:
        ai,bi=METHODS.index(a),METHODS.index(b);delta=method_boot[ai]-method_boot[bi];value=method_points[ai]-method_points[bi]
        for group,keep in [(name,np.array([i==j for i in range(len(groups))])) for j,name in enumerate(groups)]+[('macro',np.ones(len(groups),bool)),('macro_excluding_ProGAN',np.array([g.lower()!='progan' for g in groups]))]:
            for k,metric in enumerate(METRICS):
                if b=='B0_raw_full' and metric!='AUC':continue
                distribution=delta[:,keep,k].mean(1);low,high=np.nanquantile(distribution,[.025,.975])
                pair_rows.append({'detector':det,'candidate':a,'reference':b,'generator':group,'metric':metric,
                     'delta':float(value[keep,k].mean()),'low':float(low),'high':float(high),'invalid_bootstrap':int((~np.isfinite(distribution)).sum()),
                     'primary':(a,b) in PAIRS[:5]})
    csvwrite(folder/'method_generator_metrics.csv',method_rows);csvwrite(folder/'seed_macro_metrics.csv',seed_rows);csvwrite(folder/'paired_deltas.csv',pair_rows)
    np.savez_compressed(folder/'method_bootstrap.npz',metrics=method_boot,methods=np.array(METHODS),generators=np.array(groups),metric_names=np.array(METRICS))
    data=records();valid=np.load(ROOT/'features'/det/'main_valid.npy');scores=np.load(ROOT/'predictions'/det/'scores.npy',mmap_mode='r')
    baseline=[];labels=np.array([r['label'] for r in data]);generators=np.array([r['generator'] for r in data])
    for method,column in [('B0_raw_aligned',0),('B0_raw_full',3)]:
        raw=np.load(ROOT/'features'/det/'raw_logits.npy',mmap_mode='r')[:,column]
        for group in groups:
            mask=np.isfinite(raw)&(generators==group)
            if len(np.unique(labels[mask]))==2:
                baseline.append({'detector':det,'method':method,'generator':group,'nReal':int((mask&(labels==0)).sum()),'nFake':int((mask&(labels==1)).sum()),
                    'AUC':float(roc_auc_score(labels[mask],raw[mask])),'AP':float(average_precision_score(labels[mask],raw[mask])),
                    'FPR_default_threshold_0':float((raw[mask&(labels==0)]>0).mean()),'recall_default_threshold_0':float((raw[mask&(labels==1)]>0).mean())})
    csvwrite(folder/'native_baseline_all_available_images.csv',baseline)
    errors(det,conditions,scores,valid,data)
    dump(folder/'summary.json',{'status':'COMPLETE','detector':det,'bootstrap':2000,'component_seed':20261019,'methods':len(METHODS),
         'conditions':len(conditions),'generators':len(groups),'main_valid':int(valid.sum()),'seconds':time.time()-started,
         'aggregation':'mean of own five outer metrics within seed, then three seeds; LR deterministic five only; B0 one ranking with five threshold views',
         'interval_scope':'fixed models/thresholds external content resampling only; excludes training/calibration/selection uncertainty; multiplicity uncorrected',
         'Wilsons':'auxiliary per-model file-count intervals; component bootstrap is primary when content repeats'})
    print('STATISTICS_COMPLETE',det,flush=True)

if __name__=='__main__':main()
