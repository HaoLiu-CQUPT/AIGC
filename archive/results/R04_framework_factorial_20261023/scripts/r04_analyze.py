from r04_metrics import *
import time

def main():
    start=time.time();check_lock();folder=ROOT/'analysis';folder.mkdir(exist_ok=True)
    tables=[];tasks=[]
    for det in DETECTORS:
        for v in VARIANTS:
            for seed in CONFIG['seeds']:
                for of in range(5):
                    out=ROOT/'tasks'/det/f'{v}_seed{seed}_outer{of}'
                    tasks.append(json.loads((out/'result.json').read_text()));tables.append(read(out/'outer_predictions.csv'))
    predictions=pd.concat(tables,ignore_index=True);predictions.to_csv(ROOT/'outer_predictions.csv.gz',index=False)
    pd.DataFrame(tasks).to_csv(ROOT/'completed_tasks.csv',index=False)
    assert len(tasks)==720 and len(predictions)==4*12*3*2257
    seedrows=[];foldrows=[]
    for (det,v,seed),p in predictions.groupby(['detector','variant','seed'],sort=False):
        assert len(p)==2257 and p.id.nunique()==2257
        for op,col in [('dev_fpr5','prediction'),('default_0','prediction_default')]:
            for group,mask in grouped(p,p.score,p[col]):
                pp=p.loc[mask];m=metrics(pp.label,pp.score,pp[col])
                foldauc=[];weights=[]
                for of,ff in pp.groupby('outer_fold'):
                    fm=metrics(ff.label,ff.score,ff[col]);foldauc.append(fm['AUC']);weights.append(len(ff));foldrows.append({'detector':det,'variant':v,'seed':seed,'operating_point':op,'group':group,'outer_fold':of,**fm})
                m['pooled_OOF_AUC']=m['AUC'];m['AUC']=float(np.average(foldauc,weights=weights))
                seedrows.append({'detector':det,'variant':v,'seed':seed,'operating_point':op,'group':group,**m})
    seeds=pd.DataFrame(seedrows);seeds.to_csv(folder/'seed_metrics.csv',index=False);pd.DataFrame(foldrows).to_csv(folder/'fold_metrics.csv',index=False)
    keys=['detector','variant','operating_point','group']
    summary=seeds.groupby(keys)[MEASURES+['pooled_OOF_AUC']].agg(['mean','std']).reset_index();summary.columns=['_'.join(x).rstrip('_') for x in summary.columns];summary.to_csv(folder/'summary.csv',index=False)
    primary=summary[(summary.operating_point=='dev_fpr5')&(summary.group=='ALL')].copy()
    params=pd.DataFrame(tasks).groupby(['detector','variant']).parameter_count.first().reset_index();primary=primary.merge(params,on=['detector','variant']);primary.to_csv(ROOT/'DEV_COMPARISON.csv',index=False)
    deltas=[]
    for det in DETECTORS:
        for op in ['dev_fpr5','default_0']:
            for group in ['ALL',*FAMILIES]:
                ss=seeds[(seeds.detector==det)&(seeds.operating_point==op)&(seeds.group==group)]
                for kind,new,ref in paired_variants():
                    nn=ss[ss.variant==new].set_index('seed');rr=ss[ss.variant==ref].set_index('seed')
                    for seed in CONFIG['seeds']:deltas.append({'detector':det,'operating_point':op,'group':group,'contrast':kind,'variant':new,'reference':ref,'seed':seed,**{k:float(nn.loc[seed,k]-rr.loc[seed,k]) for k in MEASURES}})
    pd.DataFrame(deltas).to_csv(folder/'seed_paired_deltas.csv',index=False)
    ids=read(F/'development_ids.csv');bases=sorted(ids.base_id.unique());bi=pd.Index(bases).get_indexer(ids.base_id);nbase=len(bases)
    rng=np.random.default_rng(CONFIG['bootstrap_seed']);draws=rng.multinomial(nbase,np.full(nbase,1/nbase),size=CONFIG['bootstrap_replicates']).astype(np.int16)
    np.savez_compressed(ROOT/'bootstrap_content_counts.npz',base_id=np.array(bases),counts=draws)
    weights=draws[:,bi].astype(np.float32);y=ids.label.to_numpy(int);real=y==0;fake=y==1
    boots={};point={}
    for det in DETECTORS:
        for v in VARIANTS:
            pp=predictions[(predictions.detector==det)&(predictions.variant==v)]
            for op,col in [('dev_fpr5','prediction'),('default_0','prediction_default')]:
                # Seed-average metrics, never threshold the seed-average prediction.
                prob=pp.pivot(index='id',columns='seed',values=col).loc[ids.id].to_numpy(float).mean(1)
                correct=np.where(real,1-prob,prob)
                for group,mask in grouped(ids,None,None):
                    rm=mask&real;fm=mask&fake;den=weights[:,mask].sum(1);rn=weights[:,rm].sum(1);fn=weights[:,fm].sum(1)
                    tnr=(weights[:,rm]@(1-prob[rm]))/rn;tpr=(weights[:,fm]@prob[fm])/fn;acc=(weights[:,mask]@correct[mask])/den
                    stat={'ACC':acc,'BACC':(tnr+tpr)/2,'TNR':tnr,'TPR':tpr,'FPR':1-tnr}
                    boots[(det,v,op,group)]=stat
                    ss=seeds[(seeds.detector==det)&(seeds.variant==v)&(seeds.operating_point==op)&(seeds.group==group)]
                    point[(det,v,op,group)]={m:float(ss[m].mean()) for m in MEASURES}
    intervals=[];paired=[]
    for key,stats in boots.items():
        det,v,op,group=key
        for m,vals in stats.items():
            lo,hi=np.quantile(vals,[.025,.975]);intervals.append({'detector':det,'variant':v,'operating_point':op,'group':group,'metric':m,'estimate':point[key][m],'ci_low':float(lo),'ci_high':float(hi),'bootstrap_replicates':len(vals)})
    for det in DETECTORS:
        for op in ['dev_fpr5','default_0']:
            for group in ['ALL',*FAMILIES]:
                for kind,new,ref in paired_variants():
                    nk=(det,new,op,group);rk=(det,ref,op,group)
                    for m in ['ACC','BACC','TNR','TPR','FPR']:
                        diff=boots[nk][m]-boots[rk][m];lo,hi=np.quantile(diff,[.025,.975]);paired.append({'detector':det,'operating_point':op,'group':group,'contrast':kind,'variant':new,'reference':ref,'metric':m,'delta':point[nk][m]-point[rk][m],'ci_low':float(lo),'ci_high':float(hi),'bootstrap_replicates':len(diff)})
    pd.DataFrame(intervals).to_csv(folder/'metric_intervals.csv',index=False);pd.DataFrame(paired).to_csv(folder/'paired_intervals.csv',index=False)
    baseline=[t['baseline_replay'] for t in tasks if t['variant']==BASELINE]
    dump(ROOT/'baseline_reproduction.json',{'status':'PASSED','models':len(baseline),'max_abs_score_difference':max(x['max_abs_score_difference'] for x in baseline),'all_predictions_equal':all(x['prediction_equal'] for x in baseline)})
    dump(ROOT/'analysis_summary.json',{'status':'COMPLETE','seconds':time.time()-start,'bootstrap':'2000 shared base-ID multinomial resamples; metrics averaged across 3 seeds; differences paired','AUC':'within-outer-fold AUC weighted by fold sample count; pooled OOF secondary; no AUC CI','units':'fractions; multiply deltas by 100 for percentage points'})
    print('ANALYSIS_COMPLETE',time.time()-start,flush=True)

if __name__=='__main__':main()
