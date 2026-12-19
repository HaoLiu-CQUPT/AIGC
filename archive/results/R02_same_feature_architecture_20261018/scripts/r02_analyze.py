import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,re
from r02_common import *
KEYS=[g+'_AUC' for g in FAMILIES]+['macro_AUC','worst_AUC','FPR','recall','balanced_accuracy']+[g+'_recall' for g in FAMILIES]+[g+'_balanced_accuracy' for g in FAMILIES]+['macro_recall','worst_recall','macro_balanced_accuracy','worst_balanced_accuracy']
def measure(ids,s,pr):
    y=ids.label.to_numpy(int);groups=ids.group.to_numpy();n=len(ids);aa=aucs(ids,s,np.ones(n,bool));real=y==0;fp=int(pr[real].sum());nr=int(real.sum());fpr=fp/nr;rec=float(pr[~real].mean());lo,hi=wilson(fp,nr)
    return {**aa,'Real_n':nr,'FP':fp,'FPR':fpr,'FPR_wilson_low':lo,'FPR_wilson_high':hi,'fake_n':int((~real).sum()),'TP':int(pr[~real].sum()),'recall':rec,'balanced_accuracy':(1-fpr+rec)/2,**{g+'_recall':float(pr[groups==g].mean()) for g in FAMILIES},**{g+'_balanced_accuracy':float((1-fpr+pr[groups==g].mean())/2) for g in FAMILIES},'macro_recall':float(np.mean([pr[groups==g].mean() for g in FAMILIES])),'worst_recall':float(min(pr[groups==g].mean() for g in FAMILIES)),'macro_balanced_accuracy':float(np.mean([(1-fpr+pr[groups==g].mean())/2 for g in FAMILIES])),'worst_balanced_accuracy':float(min((1-fpr+pr[groups==g].mean())/2 for g in FAMILIES))}
def pairs():
    ps=[]
    for seed in CONFIG['seeds']:
        sx=f'S_X_seed{seed}';sr=f'S_R_seed{seed}';dx=f'D_X_seed{seed}';dr=f'D_R_seed{seed}'
        ps += [(sr,dr),(dr,dx),(sr,sx),(dx,sx),(dx,'Hx_LR'),(sx,'Hx_LR'),(sr,'Old_Cfull_R')]
    return ps+[('Hx_LR','B0_raw')]
def main():
    check_lock();t0=time.time();assert json.loads((ROOT/'training_summary.json').read_text())['total_fits']==810
    assert json.loads((ROOT/'LR_summary.json').read_text())['status']=='COMPLETE'
    ids=read(F/'development_ids.csv');n=len(ids);y=ids.label.to_numpy(int);groups=ids.group.to_numpy();bases=ids.base_id.to_numpy();outs=[read(ROOT/'score_outer_predictions.csv'),read(ROOT/'reused_outer_predictions.csv.gz')];inners=[read(ROOT/'score_inner_oof_predictions.csv.gz'),read(ROOT/'reused_inner_oof_predictions.csv.gz')];results=json.loads((ROOT/'LR_results.json').read_text()); historical=json.loads((SOURCE/'all_fit_results.json').read_text()); mapping=read(ROOT/'method_source_mapping.csv'); rev={r.R01_method:(r.alias+'_seed'+str(r.seed) if r.alias.startswith('S_') else r.alias) for r in mapping.itertuples()}; results += [{**r,'method':rev[r['method']]} for r in historical if r['method'] in rev];inner_metrics=[]
    for det in DETECTORS:
        for v in CONFIG['variants']:
            for seed in CONFIG['seeds']:
                for of in range(5):
                    folder=ROOT/'tasks'/det/f'{v}_seed{seed}_outer{of}';r=json.loads((folder/'result.json').read_text());results.append(r)
                    outs.append(read(folder/'outer_predictions.csv'));inners.append(read(folder/'inner_oof_predictions.csv.gz'));inner_metrics.append(read(folder/'inner_metrics.csv'))
    out=pd.concat(outs,ignore_index=True);inner=pd.concat(inners,ignore_index=True)
    assert len(out)==2257*21*3 and not out.duplicated(['detector','method','id']).any()
    out.to_csv(ROOT/'outer_predictions.csv.gz',index=False);inner.to_csv(ROOT/'inner_oof_predictions.csv.gz',index=False);pd.concat(inner_metrics,ignore_index=True).to_csv(ROOT/'learned_inner_metrics.csv',index=False)
    dump(ROOT/'all_fit_results.json',results);res={(r['detector'],r['method'],r['outer_fold']):r for r in results}
    foldrows=[];thresholds=[];scales=[];costs=[];groupops=[]
    for (det,name,of),p in out.groupby(['detector','method','outer_fold'],sort=False):
        r=res[det,name,of];aa=measure(p,p.score.to_numpy(),p.prediction.to_numpy(int));foldrows.append({'detector':det,'method':name,'seed':r['seed'],'outer_fold':of,**aa,'train_macro_AUC':r['train_macro_AUC'],'train_validation_gap':r['train_validation_gap'],'epoch':r.get('epoch'),'selected_C':r.get('selected_C')})
        thresholds.append({k:r.get(k) for k in ['detector','method','seed','outer_fold','threshold','threshold_source','calibration_Real_n','calibration_FP','score_definition','epoch','selected_C']}|{'comparison':'score>threshold','target_FPR':.05,'inner_epochs':json.dumps(r.get('inner_epochs')),'sources':'inner_oof_predictions.csv.gz filtered detector/method/outer_fold/label=0'})
        for source,df in [('outer_validation',p),('inner_OOF_calibration',inner[(inner.detector==det)&(inner.method==name)&(inner.outer_fold==of)])]:
            for label in [0,1]:
                s=df.loc[df.label==label,'score'].to_numpy();scales.append({'detector':det,'method':name,'outer_fold':of,'source':source,'label':label,'n':len(s),'min':s.min(),'q05':np.quantile(s,.05),'median':np.median(s),'q95':np.quantile(s,.95),'max':s.max(),'threshold':r['threshold']})
        om=r.get('outer_fit',{});costs.append({'detector':det,'method':name,'seed':r['seed'],'outer_fold':of,'parameter_count':om.get('parameter_count',r.get('parameter_count')),'dimension':CONFIG['dimensions'][det] if bool(re.search(r'_seed\d+$',name)) else None,'task_wall_seconds':r.get('task_wall_seconds'),'outer_fit_seconds':om.get('fit_seconds'),'peak_worker_RSS_MiB':r.get('peak_RSS_MiB'),'epoch':r.get('epoch'),'VAE_calls':0,'detector_forwards_training':0,'training_GPU_bytes':0})
    fm=pd.DataFrame(foldrows);fm.to_csv(ROOT/'fold_metrics.csv',index=False);pd.DataFrame(thresholds).to_csv(ROOT/'thresholds.csv',index=False);pd.DataFrame(scales).to_csv(ROOT/'score_scale_checks.csv',index=False);pd.DataFrame(costs).to_csv(ROOT/'costs.csv',index=False)
    provenance=json.loads((ROOT/'bootstrap_provenance.json').read_text());assert sha(ROOT/'bootstrap_content_draws.npz')==provenance['sha256']
    archive=np.load(ROOT/'bootstrap_content_draws.npz',allow_pickle=True);ub,bidx=np.unique(bases,return_inverse=True);assert np.array_equal(ub,archive['base_ids']);draws=archive['group_multiplicities'];assert draws.shape==(2000,2010)
    metrics=[];cis=[];deltas=[];mean_deltas=[];seedrows=[];transfers=[];errorids=[];bootsave={'metric_names':np.array(KEYS)};allmeanboot={};allmeanpoint={};ps=pairs()
    for det in DETECTORS:
        score={};pred={};points={};pre={};boot={}
        for name,part in out[out.detector==det].groupby('method',sort=False):
            p=part.set_index('id').loc[ids.id];assert np.array_equal(p.label,y) and np.array_equal(p.base_id,bases)
            s=p.score.to_numpy();pr=p.prediction.to_numpy(int);assert np.isfinite(s).all() and np.array_equal(pr,(s>p.threshold).astype(int))
            score[name]=s;pred[name]=pr;aa=measure(ids,s,pr);fr=fm[(fm.detector==det)&(fm.method==name)]
            point={'detector':det,'method':name,'seed':int(p.seed.iloc[0]),'deterministic_reference':not bool(re.search(r'_seed\d+$',name)),**aa,'fold_mean_macro_AUC':float(fr.macro_AUC.mean()),'fold_min_macro_AUC':float(fr.macro_AUC.min()),'mean_train_validation_gap':float(fr.train_validation_gap.mean())};metrics.append(point);points[name]=point
            for g in FAMILIES:
                ix=np.flatnonzero((groups=='Real')|(groups==g));ix=ix[np.argsort(s[ix],kind='mergesort')];starts=np.r_[0,np.flatnonzero(np.diff(s[ix]))+1];pre[name,g]=(ix,starts,y[ix])
            boot[name]=np.empty((2000,len(KEYS)),float)
            for scope,df in [('merged_OOF',p)]+[(str(of),p[p.outer_fold==of]) for of in range(5)]:
                real=df[df.label==0];fp=int(real.prediction.sum());nr=len(real);lo,hi=wilson(fp,nr)
                for g in FAMILIES:
                    fake=df[df.group==g];rec=float(fake.prediction.mean());groupops.append({'detector':det,'method':name,'scope':scope,'generator':g,'shared_Real_n':nr,'FP':fp,'FPR':fp/nr,'FPR_wilson_low':lo,'FPR_wilson_high':hi,'fake_n':len(fake),'TP':int(fake.prediction.sum()),'recall':rec,'balanced_accuracy':(1-fp/nr+rec)/2})
        def wa(name,g,w):
            ix,starts,lab=pre[name,g];ww=w[ix];pos=np.add.reduceat(ww*lab,starts);neg=np.add.reduceat(ww*(1-lab),starts)
            return float(np.sum(pos*(np.cumsum(neg)-neg+neg*.5))/(pos.sum()*neg.sum()))
        for name in score:
            for g in FAMILIES:assert abs(wa(name,g,np.ones(n))-points[name][g+'_AUC'])<1e-12
        for rep,bw in enumerate(draws):
            w=bw[bidx]
            for name in score:
                a=[wa(name,g,w) for g in FAMILIES];pr=pred[name];fpr=float(np.sum(w[y==0]*pr[y==0])/w[y==0].sum());rec=float(np.sum(w[y==1]*pr[y==1])/w[y==1].sum());rg=[float(np.sum(w[groups==g]*pr[groups==g])/w[groups==g].sum()) for g in FAMILIES];bg=[(1-fpr+v)/2 for v in rg]
                boot[name][rep]=a+[np.mean(a),min(a),fpr,rec,(1-fpr+rec)/2]+rg+bg+[np.mean(rg),min(rg),np.mean(bg),min(bg)]
            if rep%500==0:print('BOOTSTRAP',det,rep,flush=True)
        for name,b in boot.items():
            bootsave[det+'__'+name]=b
            for j,k in enumerate(KEYS):
                lo,hi=np.percentile(b[:,j],[2.5,97.5]);cis.append({'detector':det,'method':name,'metric':k,'point':points[name][k],'low':lo,'high':hi})
        for name,ref in ps:
            for j,k in enumerate(KEYS):
                lo,hi=np.percentile(boot[name][:,j]-boot[ref][:,j],[2.5,97.5]);deltas.append({'detector':det,'candidate':name,'reference':ref,'metric':k,'delta':points[name][k]-points[ref][k],'low':lo,'high':hi,'replicates':2000})
            old=pred[ref]==y;new=pred[name]==y
            for g in ['All','Real']+FAMILIES:
                m=np.ones(n,bool) if g=='All' else groups==g;co=m&~old&new;ad=m&old&~new
                transfers.append({'detector':det,'candidate':name,'reference':ref,'group':g,'corrected_errors':int(co.sum()),'introduced_errors':int(ad.sum()),'net_corrected':int(co.sum()-ad.sum()),'both_wrong':int((m&~old&~new).sum())})
            for i in np.flatnonzero(old!=new):errorids.append({'detector':det,'candidate':name,'reference':ref,'group':groups[i],'id':ids.iloc[i].id,'base_id':bases[i],'change':'corrected' if new[i] else 'introduced','candidate_prediction':int(pred[name][i]),'reference_prediction':int(pred[ref][i])})
        mp={};mb={}
        for v in ['D_X','D_R','S_X','S_J','S_V','S_R','Hx_LR','B0_raw','Old_Cfull_R']:
            names=[f'{v}_seed{s}' for s in CONFIG['seeds']] if v in ['D_X','D_R','S_X','S_J','S_V','S_R'] else [v]
            mb[v]=np.mean([boot[k] for k in names],axis=0);mp[v]={k:float(np.mean([points[nm][k] for nm in names])) for k in KEYS}
            for k in KEYS+['fold_mean_macro_AUC','mean_train_validation_gap','FP','TP']:
                values=[points[nm][k] for nm in names];seedrows.append({'detector':det,'model':v,'metric':k,'mean':float(np.mean(values)),'min':float(min(values)),'max':float(max(values)),'sample_SD':float(np.std(values,ddof=1)) if len(values)>1 else 0,'interpretation':'mean of metrics, not ensemble; deterministic references not seed replicates'})
        strip=lambda s:re.sub(r'_seed\d+$','',s)
        for name,ref in list(dict.fromkeys((strip(a),strip(b)) for a,b in ps)):
            for j,k in enumerate(KEYS):
                lo,hi=np.percentile(mb[name][:,j]-mb[ref][:,j],[2.5,97.5]);mean_deltas.append({'detector':det,'candidate':name,'reference':ref,'metric':k,'delta':mp[name][k]-mp[ref][k],'low':lo,'high':hi,'interpretation':'three-seed metric mean; fixed OOF content bootstrap'})
        for seed in CONFIG['seeds']:
            names=[f'S_R_seed{seed}',f'S_X_seed{seed}',f'D_R_seed{seed}',f'D_X_seed{seed}']
            bb=boot[names[0]]-boot[names[1]]-boot[names[2]]+boot[names[3]]
            for j,k in enumerate(KEYS):
                lo,hi=np.percentile(bb[:,j],[2.5,97.5]);deltas.append({'detector':det,'candidate':f'interaction_seed{seed}','reference':'zero','metric':k,'delta':points[names[0]][k]-points[names[1]][k]-points[names[2]][k]+points[names[3]][k],'low':lo,'high':hi,'replicates':2000})
        bb=mb['S_R']-mb['S_X']-mb['D_R']+mb['D_X']
        for j,k in enumerate(KEYS):
            lo,hi=np.percentile(bb[:,j],[2.5,97.5]);mean_deltas.append({'detector':det,'candidate':'interaction','reference':'zero','metric':k,'delta':mp['S_R'][k]-mp['S_X'][k]-mp['D_R'][k]+mp['D_X'][k],'low':lo,'high':hi,'interpretation':'paired difference of differences; descriptive not causal'})
        allmeanboot[det]=mb;allmeanpoint[det]=mp
    equal=[]
    for name,ref in list(dict.fromkeys((re.sub(r'_seed\d+$','',a),re.sub(r'_seed\d+$','',b)) for a,b in ps)):
        b=np.mean([allmeanboot[d][name]-allmeanboot[d][ref] for d in DETECTORS],axis=0)
        for j,k in enumerate(KEYS):
            lo,hi=np.percentile(b[:,j],[2.5,97.5]);equal.append({'candidate':name,'reference':ref,'metric':k,'delta':float(np.mean([allmeanpoint[d][name][k]-allmeanpoint[d][ref][k] for d in DETECTORS])),'low':lo,'high':hi,'interpretation':'equal mean of three prespecified fixed detectors and per-seed metrics; not random detector-population inference'})
    for filename,rows in [('metrics.csv',metrics),('metric_intervals.csv',cis),('paired_deltas.csv',deltas),('seed_mean_paired_deltas.csv',mean_deltas),('seed_summary.csv',seedrows),('three_detector_equal_mean_deltas.csv',equal),('group_operating_metrics.csv',groupops),('error_transfers.csv',transfers),('error_transfer_ids.csv.gz',errorids)]:pd.DataFrame(rows).to_csv(ROOT/filename,index=False)
    np.savez_compressed(ROOT/'bootstrap_metrics.npz',**bootsave)
    dump(ROOT/'analysis_summary.json',{'status':'COMPLETE','detectors':3,'methods_each':21,'learned_seeds_all_reported':CONFIG['seeds'],'bootstrap_replicates':2000,'bootstrap_draws_sha256':sha(ROOT/'bootstrap_content_draws.npz'),'outer_rows':len(out),'inner_rows':len(inner),'pairs_per_detector':len(ps),'seconds':time.time()-t0,'uncertainty':'fixed OOF content only; no retraining/selection uncertainty','external_test_calls':0})
    print('ANALYSIS_COMPLETE',time.time()-t0,flush=True)
if __name__=='__main__':main()
