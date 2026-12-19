from r04_metrics import *
import time

def main():
    start=time.time();folder=ROOT/'external'
    frames=[pd.read_csv(folder/f'{d}_model_metrics.csv') for d in DETECTORS];models=pd.concat(frames,ignore_index=True)
    generators=sorted(set(models.group)-{'ALL'})
    # First average generators within each fixed model, then average all seeds and folds.
    macro=models[models.group!='ALL'].groupby(['detector','variant','seed','outer_fold','operating_point'])[MEASURES].mean().reset_index();macro['group']='MACRO'
    worst_index=models[models.group!='ALL'].groupby(['detector','variant','seed','outer_fold','operating_point']).BACC.idxmin()
    worst=models.loc[worst_index].copy();worst['worst_generator']=worst['group'];worst['group']='WORST'
    models=pd.concat([models,macro,worst],ignore_index=True);models.to_csv(folder/'all_model_metrics.csv',index=False)
    keys=['detector','variant','operating_point','group']
    summary=models.groupby(keys)[MEASURES].agg(['mean','std']).reset_index();summary.columns=['_'.join(c).rstrip('_') for c in summary.columns]
    summary.to_csv(folder/'summary.csv',index=False)
    main=summary[(summary.operating_point=='dev_fpr5')&summary.group.isin(['ALL','MACRO','WORST'])];main.to_csv(ROOT/'EXTERNAL_COMPARISON.csv',index=False)
    delta=[]
    for det in DETECTORS:
        for op in ['dev_fpr5','default_0']:
            for g in ['ALL','MACRO',*generators]:
                ss=summary[(summary.detector==det)&(summary.operating_point==op)&(summary.group==g)].set_index('variant')
                pairs=paired_variants()+[('vs_native',v,'B0_raw_aligned') for v in VARIANTS]+[('vs_Hx_LR',v,'Hx_LR') for v in VARIANTS]
                for kind,v,ref in pairs:
                    delta.append({'detector':det,'operating_point':op,'group':g,'contrast':kind,'variant':v,'reference':ref,**{m:float(ss.loc[v,m+'_mean']-ss.loc[ref,m+'_mean']) for m in MEASURES}})
    pd.DataFrame(delta).to_csv(folder/'paired_deltas.csv',index=False)
    # Reuse the exact A01 2,000 component draws, which link duplicated Real images across generators.
    provenance=json.loads((A01/'bootstrap/provenance.json').read_text())
    for name,key in [('component_order.npy','component_order_sha256'),('component_weights.npy','weights_sha256')]:assert sha(A01/'bootstrap'/name)==provenance[key]
    components=np.load(A01/'bootstrap/component_order.npy');draws=np.load(A01/'bootstrap/component_weights.npy',mmap_mode='r')
    records=[json.loads(line) for line in (A01/'data_manifest.jsonl').open()]
    bi=pd.Index(components).get_indexer([r['component_id'] for r in records])
    y=np.array([r['label'] for r in records],int);valid=np.load(A01/'features/dda/main_valid.npy')
    # The historical bootstrap excludes the already recorded undecodable source;
    # require coverage of every scored row, not of failed source records.
    assert (bi[valid]>=0).all()
    real=(y==0)&valid;fake=(y==1)&valid
    nr=np.bincount(bi[real],minlength=len(components));nf=np.bincount(bi[fake],minlength=len(components));intervals=[];paired=[]
    for det in DETECTORS:
        conditions=json.loads((folder/f'{det}_conditions.json').read_text());score=np.load(folder/f'{det}_scores.npy',mmap_mode='r')
        for op in ['dev_fpr5','default_0']:
            values=[nr,nf]
            for v in VARIANTS:
                ix=[i for i,c in enumerate(conditions) if c['variant']==v]
                th=np.array([conditions[i]['threshold'] if op=='dev_fpr5' else 0. for i in ix]);assert len(ix)==15
                pred=(np.asarray(score[:,ix])>th).mean(1)
                values.extend([np.bincount(bi[real],weights=pred[real],minlength=len(components)),np.bincount(bi[fake],weights=pred[fake],minlength=len(components))])
            matrix=np.stack(values,axis=1).astype(np.float32);result=np.empty((len(draws),len(values)),np.float64)
            for begin in range(0,len(draws),128):result[begin:begin+128]=draws[begin:begin+128].astype(np.float32)@matrix
            bs={}
            for j,v in enumerate(VARIANTS):
                rn,fn=result[:,0],result[:,1];fp,tp=result[:,2+2*j],result[:,3+2*j]
                tnr=1-fp/rn;tpr=tp/fn;acc=(rn-fp+tp)/(rn+fn);bs[v]={'ACC':acc,'BACC':(tnr+tpr)/2,'TNR':tnr,'TPR':tpr,'FPR':1-tnr}
                ss=summary[(summary.detector==det)&(summary.variant==v)&(summary.operating_point==op)&(summary.group=='ALL')].iloc[0]
                for m,a in bs[v].items():
                    lo,hi=np.quantile(a,[.025,.975]);intervals.append({'detector':det,'variant':v,'operating_point':op,'group':'ALL','metric':m,'estimate':float(ss[m+'_mean']),'ci_low':float(lo),'ci_high':float(hi),'bootstrap_replicates':len(draws)})
            for kind,v,ref in paired_variants():
                for m in ['ACC','BACC','TNR','TPR','FPR']:
                    diff=bs[v][m]-bs[ref][m];lo,hi=np.quantile(diff,[.025,.975]);dd=next(r for r in delta if r['detector']==det and r['operating_point']==op and r['group']=='ALL' and r['contrast']==kind and r['variant']==v and r['reference']==ref)
                    paired.append({'detector':det,'variant':v,'reference':ref,'contrast':kind,'operating_point':op,'group':'ALL','metric':m,'delta':dd[m],'ci_low':float(lo),'ci_high':float(hi),'bootstrap_replicates':len(draws)})
    pd.DataFrame(intervals).to_csv(folder/'metric_intervals.csv',index=False);pd.DataFrame(paired).to_csv(folder/'paired_intervals.csv',index=False)
    dump(folder/'bootstrap_provenance.json',{'source':str(A01/'bootstrap/provenance.json'),'source_sha256':sha(A01/'bootstrap/provenance.json'),'replicates':2000,'unit':'historical exact/near duplicate content component','point_estimate':'equal mean of metrics from 3 seeds x 5 frozen models; no seed or model selection','CI_scope':'ALL fixed-model operating metrics only; macro and AUC point estimates; no training/calibration uncertainty; multiplicity uncorrected','shared_draws_across_all_variants_detectors':True})
    dump(ROOT/'external_analysis_summary.json',{'status':'COMPLETE','seconds':time.time()-start,'valid_N':152581,'source_N':152598,'excluded_N':17,'generator_count':len(generators),'models_per_variant':15,'primary_op':'dev_fpr5','test_threshold_tuning':False,'scope':'previously seen external benchmark; common valid subset; development-trained models only'})
    print('EXTERNAL_ANALYSIS_COMPLETE',time.time()-start,flush=True)

if __name__=='__main__':main()
