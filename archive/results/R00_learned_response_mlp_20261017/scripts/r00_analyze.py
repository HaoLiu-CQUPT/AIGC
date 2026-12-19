from r00_train import *
def main():
    t0=time.time();assert json.loads((ROOT/'training_summary.json').read_text())['status']=='COMPLETE'
    ids,_,_,_,_=data();n=len(ids);y=ids.label.to_numpy(int);groups=ids.group.to_numpy();bases=ids.base_id.to_numpy();results=[];outs=[];inners=[];inner_metrics=[];fits=[]
    for name,variant,seed in specs():
        for of in range(5):
            d=ROOT/'tasks'/f'{name}_outer{of}';r=json.loads((d/'result.json').read_text());results.append(r);outs.append(read(d/'outer_predictions.csv'));inners.append(read(d/'inner_oof_predictions.csv.gz'));inner_metrics.append(read(d/'inner_metrics.csv'))
            fits.extend([{'method':name,'outer_fold':of,**v} for v in json.loads((d/'fit_details.json').read_text())])
    out=pd.concat(outs,ignore_index=True);inner=pd.concat(inners,ignore_index=True);assert len(out)==n*12 and not out.duplicated(['method','id']).any()
    out.to_csv(ROOT/'outer_predictions.csv',index=False);inner.to_csv(ROOT/'inner_oof_predictions.csv.gz',index=False);pd.concat(inner_metrics,ignore_index=True).to_csv(ROOT/'inner_metrics.csv',index=False);dump(ROOT/'fit_details.json',fits);dump(ROOT/'selected_epochs.json',results)
    hist=read(E03/'outer_predictions.csv');hist['method']='HIST_'+hist.method
    extra=read(E01/'outer_predictions.csv');extra=extra[extra.method.isin(['GR','G4'])].copy();extra['method']='HIST_E01_'+extra.method
    hist=pd.concat([hist,extra],ignore_index=True);hist.to_csv(ROOT/'historical_outer_predictions.csv.gz',index=False)
    dump(ROOT/'historical_prediction_sources.json',{'E03_outer_predictions_sha256':sha(E03/'outer_predictions.csv'),'E01_outer_predictions_sha256':sha(E01/'outer_predictions.csv'),'E03_fold_metrics_sha256':sha(E03/'fold_metrics.csv'),'E01_fold_metrics_sha256':sha(E01/'fold_metrics.csv'),'usage':'existing OOF predictions and thresholds only; no historical training or detector inference rerun'})
    combined=pd.concat([out,hist],ignore_index=True);assert not combined.duplicated(['method','id']).any()
    thresholds=[];foldrows=[];scales=[];costs=[]
    for r in results:
        name=r['method'];of=r['outer_fold'];part=out[(out.method==name)&(out.outer_fold==of)];nr=int((part.label==0).sum());fp=int(part.loc[part.label==0,'prediction'].sum());rec=float(part.loc[part.label==1,'prediction'].mean())
        foldrows.append({k:v for k,v in r.items() if k in ['method','seed','outer_fold','macro_AUC','worst_AUC','worst_group','train_macro_AUC','train_validation_gap'] or k.endswith('_AUC')}|{'Real_n':nr,'FP':fp,'FPR':fp/nr,'recall':rec,'balanced_accuracy':(1-fp/nr+rec)/2})
        thresholds.append({k:r[k] for k in ['method','seed','outer_fold','threshold','threshold_source','calibration_Real_n','calibration_FP','score_definition']}|{'comparison':'score>threshold','target_FPR':.05,'selected_epoch':r['epoch'],'inner_epochs':json.dumps(r['inner_epochs'])})
        for source,df in [('outer_validation',part),('inner_OOF_calibration',inner[(inner.method==name)&(inner.outer_fold==of)])]:
            for label in [0,1]:
                s=df.loc[df.label==label,'score'].to_numpy();scales.append({'method':name,'outer_fold':of,'source':source,'label':label,'n':len(s),'score_min':float(s.min()),'score_q05':float(np.quantile(s,.05)),'score_median':float(np.median(s)),'score_q95':float(np.quantile(s,.95)),'score_max':float(s.max()),'threshold':r['threshold']})
        p=ROOT/'tasks'/f'{name}_outer{of}';files=list(p.glob('outer_model*'));costs.append({'method':name,'seed':r['seed'],'outer_fold':of,'task_wall_seconds':r['task_wall_seconds'],'outer_fit_seconds':r['outer_fit']['fit_seconds'],'peak_worker_RSS_MiB':r['peak_RSS_MiB'],'parameter_count':35425,'response_extractor_parameters':34880,'fusion_parameters':545,'serialized_outer_model_bytes':sum(f.stat().st_size for f in files),'outer_epoch':r['epoch'],'GPU_memory_bytes_training':0,'detector_forwards_training':0,'VAE_calls':0})
    pd.DataFrame(foldrows).to_csv(ROOT/'fold_metrics.csv',index=False);pd.DataFrame(thresholds).to_csv(ROOT/'thresholds.csv',index=False);pd.DataFrame(scales).to_csv(ROOT/'score_scale_checks.csv',index=False);pd.DataFrame(costs).to_csv(ROOT/'costs.csv',index=False)
    hfm=read(E03/'fold_metrics.csv');hfm['method']='HIST_'+hfm.method;hfm2=read(E01/'fold_metrics.csv');hfm2=hfm2[hfm2.method.isin(['GR','G4'])].copy();hfm2['method']='HIST_E01_'+hfm2.method
    allfold=pd.concat([pd.DataFrame(foldrows),hfm,hfm2],ignore_index=True);allfold.to_csv(ROOT/'all_fold_metrics.csv',index=False)
    oof={};pred={};metrics=[];saturation=[]
    for name,frame in combined.groupby('method',sort=False):
        frame=frame.set_index('id').loc[ids.id];assert np.array_equal(frame.label,y) and np.array_equal(frame.base_id,bases)
        s=frame.score.to_numpy();pr=frame.prediction.to_numpy(int);assert np.isfinite(s).all() and np.array_equal(pr,(s>frame.threshold).astype(int));oof[name]=s;pred[name]=pr
        aa=aucs(ids,s,np.ones(n,bool));nr=int((y==0).sum());fp=int(pr[y==0].sum());rec=float(pr[y==1].mean());lo,hi=wilson(fp,nr);fm=allfold[allfold.method==name]
        metrics.append({'method':name,'seed':int(frame.seed.iloc[0]) if 'seed' in frame and pd.notna(frame.seed.iloc[0]) else None,'evidence':'historical frozen scores' if name.startswith('HIST_') else 'R00 new representation',**aa,'fold_mean_macro_AUC':float(fm.macro_AUC.mean()),'fold_min_macro_AUC':float(fm.macro_AUC.min()),'Real_n':nr,'FP':fp,'FPR':fp/nr,'FPR_wilson_low':lo,'FPR_wilson_high':hi,'fake_n':int((y==1).sum()),'TP':int(pr[y==1].sum()),'recall':rec,'balanced_accuracy':(1-fp/nr+rec)/2,**{g+'_recall':float(pr[groups==g].mean()) for g in FAMILIES},'mean_train_validation_gap':float(fm.train_validation_gap.mean())})
        if not name.startswith('HIST_'):
            probability=expit(s);p32=torch.sigmoid(torch.tensor(s,dtype=torch.float32)).numpy();saturation.append({'method':name,'pre_sigmoid_macro_AUC':aa['macro_AUC'],'probability_macro_AUC':aucs(ids,probability,np.ones(n,bool))['macro_AUC'],'float32_probability_macro_AUC':aucs(ids,p32,np.ones(n,bool))['macro_AUC'],'float32_exact_one':int((p32==1).sum()),'float32_exact_zero':int((p32==0).sum())})
    pd.DataFrame(metrics).to_csv(ROOT/'metrics.csv',index=False);pd.DataFrame(saturation).to_csv(ROOT/'saturation_checks.csv',index=False)
    operating=[]
    for name,frame in combined.groupby('method',sort=False):
        for scope in ['merged_OOF']+list(range(5)):
            part=frame if scope=='merged_OOF' else frame[frame.outer_fold==scope]
            real=part[part.label==0];fp=int(real.prediction.sum());nr=len(real);lo,hi=wilson(fp,nr)
            for family in FAMILIES:
                fake=part[part.group==family];rec=float(fake.prediction.mean());operating.append({'method':name,'scope':scope,'generator':family,'shared_Real_n':nr,'FP':fp,'FPR':fp/nr,'FPR_wilson_low':lo,'FPR_wilson_high':hi,'fake_n':len(fake),'TP':int(fake.prediction.sum()),'recall':rec,'balanced_accuracy':(1-fp/nr+rec)/2,'decision':'score>fold-specific training-side inner-OOF Real threshold'})
    pd.DataFrame(operating).to_csv(ROOT/'group_operating_metrics.csv',index=False)
    legacy_manifest=read(E03/'artifact_sha256.csv').set_index('path');expected_draw_hash=legacy_manifest.loc['bootstrap_content_draws.npz','sha256'];assert sha(E03/'bootstrap_content_draws.npz')==expected_draw_hash
    # E03 stored its trusted string IDs as a NumPy object array, not Unicode.
    ub,bidx=np.unique(bases,return_inverse=True);draw_archive=np.load(E03/'bootstrap_content_draws.npz',allow_pickle=True);assert np.array_equal(ub,draw_archive['base_ids']);draws=draw_archive['group_multiplicities'];assert draws.shape==(2000,2010)
    shutil_source=E03/'bootstrap_content_draws.npz';import shutil;shutil.copy2(shutil_source,ROOT/'bootstrap_content_draws.npz')
    pre={}
    for name,s in oof.items():
        for g in FAMILIES:
            ix=np.flatnonzero((groups=='Real')|(groups==g));ix=ix[np.argsort(s[ix],kind='mergesort')];starts=np.r_[0,np.flatnonzero(np.diff(s[ix]))+1];pre[name,g]=(ix,starts,y[ix])
    def wa(name,g,w):
        ix,starts,lab=pre[name,g];ww=w[ix];pos=np.add.reduceat(ww*lab,starts);neg=np.add.reduceat(ww*(1-lab),starts);return float(np.sum(pos*(np.cumsum(neg)-neg+neg*.5))/(pos.sum()*neg.sum()))
    for name in oof:
        for g in FAMILIES:assert abs(wa(name,g,np.ones(n))-next(r[g+'_AUC'] for r in metrics if r['method']==name))<1e-12
    boot={k:[] for k in oof}
    for rep,bw in enumerate(draws):
        w=bw[bidx]
        for name in oof:
            aa=[wa(name,g,w) for g in FAMILIES];fpr=float(np.sum(w[y==0]*pred[name][y==0])/w[y==0].sum());rec=float(np.sum(w[y==1]*pred[name][y==1])/w[y==1].sum());boot[name].append(aa+[float(np.mean(aa)),float(min(aa)),fpr,rec,(1-fpr+rec)/2])
        if rep%500==0:print('BOOTSTRAP',rep,flush=True)
    keys=[g+'_AUC' for g in FAMILIES]+['macro_AUC','worst_AUC','FPR','recall','balanced_accuracy'];boot={k:np.asarray(v) for k,v in boot.items()};np.savez_compressed(ROOT/'bootstrap_metrics.npz',metric_names=np.array(keys),**boot);point={r['method']:r for r in metrics};ci=[];deltas=[];pairs=[]
    refs=['HIST_B0_raw','HIST_B0_LR','HIST_BJ','HIST_GJ_fixed_LR','HIST_LR_tuned','HIST_E01_GR']
    for name,v,s in specs():
        pairs.extend((name,r) for r in refs+[f'HIST_MLP_seed{s}'])
        if v!='X_control':pairs.append((name,f'X_control_seed{s}'))
        if v=='Full_response':pairs.extend((name,f'{r}_seed{s}') for r in ['JPEG_only','VAE_only'])
    for name,b in boot.items():
        for j,k in enumerate(keys):
            lo,hi=np.percentile(b[:,j],[2.5,97.5]);ci.append({'method':name,'metric':k,'point':point[name][k],'low':lo,'high':hi})
    for name,ref in pairs:
        for j,k in enumerate(keys):
            lo,hi=np.percentile(boot[name][:,j]-boot[ref][:,j],[2.5,97.5]);deltas.append({'candidate':name,'reference':ref,'metric':k,'delta':point[name][k]-point[ref][k],'low':lo,'high':hi,'replicates':2000,'unit':'base_id','uncertainty':'fixed OOF content sampling; excludes retraining/experiment selection'})
    pd.DataFrame(ci).to_csv(ROOT/'metric_intervals.csv',index=False);pd.DataFrame(deltas).to_csv(ROOT/'paired_deltas.csv',index=False)
    seedrows=[];seedci=[]
    for v in VARIANTS:
        names=[f'{v}_seed{s}' for s in SEEDS];meanboot=np.mean([boot[k] for k in names],axis=0)
        for k in keys+['fold_mean_macro_AUC','mean_train_validation_gap']:
            values=[point[k0][k] for k0 in names];seedrows.append({'model':v,'metric':k,'mean':float(np.mean(values)),'min':float(min(values)),'max':float(max(values)),'sample_SD':float(np.std(values,ddof=1))})
        reflist=refs+(['X_control'] if v!='X_control' else [])+(['JPEG_only','VAE_only'] if v=='Full_response' else [])+['HIST_MLP_seed_mean']
        for ref in reflist:
            rnames=[ref] if ref in boot else ([f'HIST_MLP_seed{s}' for s in SEEDS] if ref=='HIST_MLP_seed_mean' else [f'{ref}_seed{s}' for s in SEEDS]);rb=np.mean([boot[k] for k in rnames],axis=0)
            for j,k in enumerate(keys):
                lo,hi=np.percentile(meanboot[:,j]-rb[:,j],[2.5,97.5]);seedci.append({'candidate':v+'_seed_mean','reference':ref,'metric':k,'delta':float(np.mean([point[k0][k] for k0 in names])-np.mean([point[k0][k] for k0 in rnames])),'low':lo,'high':hi,'interpretation':'mean of per-seed metrics using identical paired content draws; not ensemble'})
    pd.DataFrame(seedrows).to_csv(ROOT/'seed_summary.csv',index=False);pd.DataFrame(seedci).to_csv(ROOT/'seed_mean_paired_deltas.csv',index=False)
    transfers=[];errorids=[]
    for name,ref in pairs:
        old=pred[ref]==y;new=pred[name]==y
        for g in ['All','Real']+FAMILIES:
            m=np.ones(n,bool) if g=='All' else groups==g;corrected=m&~old&new;added=m&old&~new;transfers.append({'candidate':name,'reference':ref,'group':g,'corrected_errors':int(corrected.sum()),'introduced_errors':int(added.sum()),'net_corrected':int(corrected.sum()-added.sum()),'both_wrong':int((m&~old&~new).sum())})
            for i in np.flatnonzero(corrected|added):errorids.append({'candidate':name,'reference':ref,'group':g,'id':ids.iloc[i].id,'base_id':bases[i],'change':'corrected' if corrected[i] else 'introduced'})
    pd.DataFrame(transfers).to_csv(ROOT/'error_transfers.csv',index=False);pd.DataFrame(errorids).to_csv(ROOT/'error_transfer_ids.csv',index=False)
    dump(ROOT/'analysis_summary.json',{'status':'COMPLETE','new_methods':12,'historical_methods':len(oof)-12,'bootstrap_replicates':2000,'bootstrap_draws_sha256':sha(ROOT/'bootstrap_content_draws.npz'),'new_prediction_rows':len(out),'inner_prediction_rows':len(inner),'seconds':time.time()-t0,'independent_calibration':False,'new_blind_test':False})
    print('ANALYSIS_COMPLETE',time.time()-t0,flush=True)
if __name__=='__main__':main()
