from e03_run import *
t0=time.time()
assert json.loads((ROOT/'training_summary.json').read_text())['status']=='COMPLETE'
ids,folds,early,X,outer=data();n=len(ids);y=ids.label.to_numpy(int);groups=ids.group.to_numpy();bases=ids.base_id.to_numpy()
results=[];outs=[];inners=[];gridmetrics=[];fits=[]
for name,kind,seed in specs():
    for of in range(5):
        p=ROOT/'tasks'/f'{name}_outer{of}';r=json.loads((p/'result.json').read_text());results.append(r)
        outs.append(read(p/'outer_predictions.csv'))
        inn=read(p/'inner_grid_predictions.csv.gz');inners.append(inn[inn.selected_config].copy())
        gridmetrics.append(read(p/'inner_grid_metrics.csv'))
        for f in json.loads((p/'fit_details.json').read_text()):fits.append({'method':name,'seed':seed,'outer_fold':of,**f})
out=pd.concat(outs,ignore_index=True);inner=pd.concat(inners,ignore_index=True)
assert not out.duplicated(['method','id']).any() and len(out)==n*len(specs())
out.to_csv(ROOT/'outer_predictions.csv',index=False);inner.to_csv(ROOT/'inner_oof_predictions.csv.gz',index=False)
pd.concat(gridmetrics,ignore_index=True).to_csv(ROOT/'inner_grid_metrics.csv',index=False)
dump(ROOT/'fit_details.json',fits)
dump(ROOT/'selected_parameters_epochs.json',results)
foldrows=[];scale=[];thresholds=[];cost=[]
for r in results:
    name=r['method'];of=r['outer_fold'];part=out[(out.method==name)&(out.outer_fold==of)]
    nr=int((part.label==0).sum());fp=int(part.loc[part.label==0,'prediction'].sum())
    rec=float(part.loc[part.label==1,'prediction'].mean())
    foldrows.append({k:v for k,v in r.items() if k in ['method','seed','outer_fold','macro_AUC','worst_AUC','worst_group','train_macro_AUC','train_validation_gap'] or k.endswith('_AUC')}|{'Real_n':nr,'FP':fp,'FPR':fp/nr,'recall':rec,'balanced_accuracy':(1-fp/nr+rec)/2})
    thresholds.append({k:r[k] for k in ['method','seed','outer_fold','threshold','threshold_source','calibration_Real_n','calibration_FP','score_definition']}|{'comparison':'score>threshold','target_FPR':.05})
    for source,df in [('outer_validation',part),('inner_OOF_calibration',inner[(inner.method==name)&(inner.outer_fold==of)])]:
        for label in [0,1]:
            s=df.loc[df.label==label,'score'].to_numpy()
            scale.append({'method':name,'outer_fold':of,'source':source,'label':label,'n':len(s),'score_min':float(s.min()),'score_q05':float(np.quantile(s,.05)),'score_median':float(np.median(s)),'score_q95':float(np.quantile(s,.95)),'score_max':float(s.max()),'threshold':r['threshold']})
    files=list((ROOT/'tasks'/f'{name}_outer{of}').glob('outer_model*'))
    cost.append({'method':name,'seed':r['seed'],'outer_fold':of,'task_wall_seconds':r['task_wall_seconds'],'outer_fit_seconds':r['outer_fit']['fit_seconds'],'peak_worker_RSS_MiB':r['peak_RSS_MiB'],'parameter_count':r['outer_fit']['parameter_count'],'tree_nodes':r['outer_fit'].get('node_count'),'serialized_outer_model_bytes':sum(p.stat().st_size for p in files),'outer_epoch':r['epoch'],'outer_LR_iterations':r['outer_fit'].get('iterations'),'detector_forwards':0,'VAE_calls':0,'GPU_memory_MiB':0})
pd.DataFrame(foldrows).to_csv(ROOT/'fold_metrics.csv',index=False)
pd.DataFrame(thresholds).to_csv(ROOT/'thresholds.csv',index=False)
pd.DataFrame(scale).to_csv(ROOT/'score_scale_checks.csv',index=False)
pd.DataFrame(cost).to_csv(ROOT/'costs.csv',index=False)
oof={};pred={};metrics=[];saturation=[]
for name,kind,seed in specs():
    frame=out[out.method==name].set_index('id').loc[ids.id]
    s=frame.score.to_numpy();pr=frame.prediction.to_numpy();oof[name]=s;pred[name]=pr
    aa=aucs(ids,s,np.ones(n,bool));nr=int((y==0).sum());fp=int(pr[y==0].sum());rec=float(pr[y==1].mean());lo,hi=wilson(fp,nr)
    fms=[r for r in foldrows if r['method']==name]
    metrics.append({'method':name,'seed':seed,**aa,'fold_mean_macro_AUC':float(np.mean([r['macro_AUC'] for r in fms])),'fold_min_macro_AUC':float(min(r['macro_AUC'] for r in fms)),'Real_n':nr,'FP':fp,'FPR':fp/nr,'FPR_wilson_low':lo,'FPR_wilson_high':hi,'fake_n':int((y==1).sum()),'TP':int(pr[y==1].sum()),'recall':rec,'balanced_accuracy':(1-fp/nr+rec)/2,**{g+'_recall':float(pr[groups==g].mean()) for g in FAMILIES},'mean_train_validation_gap':float(np.mean([r['train_validation_gap'] for r in fms]))})
    if kind=='MLP':
        prob=frame.probability.to_numpy();prob32=torch.sigmoid(torch.tensor(s,dtype=torch.float32)).numpy()
        saturation.append({'method':name,'pre_sigmoid_macro_AUC':aa['macro_AUC'],'float64_probability_macro_AUC':aucs(ids,prob,np.ones(n,bool))['macro_AUC'],'float32_probability_macro_AUC':aucs(ids,prob32,np.ones(n,bool))['macro_AUC'],'float64_exact_zero':int((prob==0).sum()),'float64_exact_one':int((prob==1).sum()),'float32_exact_zero':int((prob32==0).sum()),'float32_exact_one':int((prob32==1).sum()),'primary_auc_and_threshold':'pre-sigmoid fusion score; same definition in training/calibration/validation'})
pd.DataFrame(metrics).to_csv(ROOT/'metrics.csv',index=False);pd.DataFrame(saturation).to_csv(ROOT/'mlp_saturation_checks.csv',index=False)
# Every model shares the same base-ID bootstrap draw and Real multiplicities.
ubase,bidx=np.unique(bases,return_inverse=True);precalc={}
for name,s in oof.items():
    for g in FAMILIES:
        ix=np.flatnonzero((groups=='Real')|(groups==g));ix=ix[np.argsort(s[ix],kind='mergesort')];val=s[ix];starts=np.r_[0,np.flatnonzero(np.diff(val))+1]
        precalc[name,g]=(ix,starts,y[ix])
def wa(name,g,w):
    ix,starts,lab=precalc[name,g];ww=w[ix];pos=np.add.reduceat(ww*lab,starts);neg=np.add.reduceat(ww*(1-lab),starts)
    return float(np.sum(pos*(np.cumsum(neg)-neg+neg*.5))/(pos.sum()*neg.sum()))
for name in oof:
    for g in FAMILIES:assert abs(wa(name,g,np.ones(n))-next(r[g+'_AUC'] for r in metrics if r['method']==name))<1e-12
rng=np.random.default_rng(20261014);boot={k:[] for k in oof};draws=[]
for rep in range(2000):
    bw=np.bincount(rng.integers(0,len(ubase),len(ubase)),minlength=len(ubase));draws.append(bw.astype(np.uint16));w=bw[bidx]
    for name in oof:
        aa=[wa(name,g,w) for g in FAMILIES];fpr=float(np.sum(w[y==0]*pred[name][y==0])/w[y==0].sum());rec=float(np.sum(w[y==1]*pred[name][y==1])/w[y==1].sum())
        boot[name].append(aa+[float(np.mean(aa)),float(min(aa)),fpr,rec,(1-fpr+rec)/2])
    if rep%500==0:print('BOOTSTRAP',rep,flush=True)
np.savez_compressed(ROOT/'bootstrap_content_draws.npz',base_ids=ubase,group_multiplicities=np.array(draws))
keys=[g+'_AUC' for g in FAMILIES]+['macro_AUC','worst_AUC','FPR','recall','balanced_accuracy']
boot={k:np.array(v) for k,v in boot.items()};point={r['method']:r for r in metrics};intervals=[];deltas=[]
for name,b in boot.items():
    for j,key in enumerate(keys):
        lo,hi=np.percentile(b[:,j],[2.5,97.5]);intervals.append({'method':name,'metric':key,'point':point[name][key],'low':lo,'high':hi})
pairs=[]
for name,kind,seed in specs():
    if kind in ['RF','MLP','LR_tuned','GJ_fixed_LR']:
        for ref in ['GJ_fixed_LR','LR_tuned','B0_raw','B0_LR','BJ']:
            if name!=ref:pairs.append((name,ref))
for name,ref in pairs:
    d=boot[name]-boot[ref]
    for j,key in enumerate(keys):
        lo,hi=np.percentile(d[:,j],[2.5,97.5]);deltas.append({'candidate':name,'reference':ref,'metric':key,'delta':point[name][key]-point[ref][key],'low':lo,'high':hi,'replicates':2000,'unit':'base_id','uncertainty':'fixed OOF content sampling, excludes retraining'})
pd.DataFrame(intervals).to_csv(ROOT/'metric_intervals.csv',index=False);pd.DataFrame(deltas).to_csv(ROOT/'paired_deltas.csv',index=False)
seedrows=[];seedci=[]
for kind in ['RF','MLP']:
    names=[f'{kind}_seed{s}' for s in SEEDS]
    for key in keys+['fold_mean_macro_AUC','mean_train_validation_gap']:
        values=[point[name][key] for name in names];seedrows.append({'model':kind,'metric':key,'mean':float(np.mean(values)),'min':float(min(values)),'max':float(max(values)),'sample_SD':float(np.std(values,ddof=1)),'seeds':json.dumps(SEEDS),'note':'seeds are repeated models on identical images, not independent test samples'})
    meanboot=np.mean([boot[name] for name in names],axis=0)
    for ref in ['GJ_fixed_LR','LR_tuned','B0_raw','B0_LR','BJ']:
        for j,key in enumerate(keys):
            lo,hi=np.percentile(meanboot[:,j]-boot[ref][:,j],[2.5,97.5]);seedci.append({'candidate':kind+'_seed_mean','reference':ref,'metric':key,'delta':float(np.mean([point[name][key] for name in names])-point[ref][key]),'low':lo,'high':hi,'interpretation':'mean of three per-seed metrics; same bootstrap images, not ensemble predictions or independent seeds'})
pd.DataFrame(seedrows).to_csv(ROOT/'seed_summary.csv',index=False);pd.DataFrame(seedci).to_csv(ROOT/'seed_mean_paired_deltas.csv',index=False)
transfers=[];errorids=[]
for name,ref in pairs:
    old=pred[ref]==y;new=pred[name]==y
    for g in ['All','Real']+FAMILIES:
        m=np.ones(n,bool) if g=='All' else groups==g;corrected=m&~old&new;added=m&old&~new
        transfers.append({'candidate':name,'reference':ref,'group':g,'corrected_errors':int(corrected.sum()),'introduced_errors':int(added.sum()),'net_corrected':int(corrected.sum()-added.sum()),'both_wrong':int((m&~old&~new).sum())})
        for i in np.flatnonzero(corrected|added):errorids.append({'candidate':name,'reference':ref,'group':g,'id':ids.iloc[i].id,'base_id':bases[i],'change':'corrected' if corrected[i] else 'introduced'})
pd.DataFrame(transfers).to_csv(ROOT/'error_transfers.csv',index=False);pd.DataFrame(errorids).to_csv(ROOT/'error_transfer_ids.csv',index=False)
dump(ROOT/'analysis_summary.json',{'status':'COMPLETE','methods':len(oof),'outer_prediction_rows':len(out),'selected_inner_prediction_rows':len(inner),'bootstrap_replicates':2000,'elapsed_seconds':time.time()-t0,'metrics':metrics,'independent_calibration':False,'new_blind_test':False})
print('ANALYSIS_COMPLETE',time.time()-t0,flush=True)
