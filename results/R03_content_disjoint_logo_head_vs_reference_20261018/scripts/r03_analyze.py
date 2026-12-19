import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,re
from r03_common import *
KEYS=['AUC','FPR','recall','balanced_accuracy']
LEARNED=list(CONFIG['variants'])
PAIR_NAMES=[('S_R','Hx_LR'),('S_R','S_X'),('S_R','D_R'),('Hx_LR','B0_raw'),('S_X','Hx_LR'),('D_X','Hx_LR'),('D_R','Hx_LR'),('D_R','D_X'),('S_R','S_J'),('S_R','S_V'),('S_R','Old_Cfull_R_tuned')]
def pairs():
    ps=[]
    for a,b in PAIR_NAMES:
        if a in LEARNED or b in LEARNED:
            ps += [(f'{a}_seed{s}' if a in LEARNED else a,f'{b}_seed{s}' if b in LEARNED else b) for s in CONFIG['seeds']]
        else:ps.append((a,b))
    return ps
def measure(p):
    real=p.label.to_numpy()==0;pred=p.prediction.to_numpy(int);fp=int(pred[real].sum());nr=int(real.sum());rec=float(pred[~real].mean());fpr=fp/nr;lo,hi=wilson(fp,nr)
    return {'AUC':float(roc_auc_score(p.label,p.score)),'Real_n':nr,'FP':fp,'FPR':fpr,'FPR_wilson_low':lo,'FPR_wilson_high':hi,'fake_n':int((~real).sum()),'TP':int(pred[~real].sum()),'recall':rec,'balanced_accuracy':(1-fpr+rec)/2}
def bootmetrics(y,s,pred,w):
    order=np.argsort(s,kind='mergesort');ss=s[order];starts=np.r_[0,np.flatnonzero(np.diff(ss))+1]
    yy=y[order];ww=w[:,order];pos=np.add.reduceat(ww*yy,starts,axis=1);neg=np.add.reduceat(ww*(1-yy),starts,axis=1)
    den=pos.sum(1)*neg.sum(1);valid=den>0
    with np.errstate(divide='ignore',invalid='ignore'):
        auc=np.sum(pos*(np.cumsum(neg,axis=1)-neg+neg*.5),axis=1)/den
        fpr=np.sum(w[:,y==0]*pred[y==0],axis=1)/w[:,y==0].sum(1);rec=np.sum(w[:,y==1]*pred[y==1],axis=1)/w[:,y==1].sum(1)
    return np.c_[auc,fpr,rec,(1-fpr+rec)/2],valid
def interval(b):
    valid=np.isfinite(b);assert valid.any();lo,hi=np.percentile(b[valid],[2.5,97.5]);return {'low':float(lo),'high':float(hi),'valid_replicates':int(valid.sum()),'invalid_replicates':int((~valid).sum())}
def main():
    check_lock();t=time.time();assert json.loads((ROOT/'training_summary.json').read_text())['total_fits']==7290;assert json.loads((ROOT/'LR_summary.json').read_text())['fits']==1890
    outs=[];inners=[];results=[];im=[]
    for branch in ['tasks','score_models']:
        for path in sorted((ROOT/branch).rglob('result.json')):
            r=json.loads(path.read_text());results.append(r);outs.append(read(path.parent/'outer_predictions.csv'));inners.append(read(path.parent/'inner_oof_predictions.csv.gz'))
            if branch=='tasks':im.append(read(path.parent/'inner_metrics.csv'))
    assert len(results)==945
    out=pd.concat(outs,ignore_index=True);inner=pd.concat(inners,ignore_index=True);assert not out.duplicated(['target','detector','method','id']).any();assert len(out)==(1130+1129+1136)*3*21
    out.to_csv(ROOT/'outer_predictions.csv.gz',index=False);inner.to_csv(ROOT/'inner_oof_predictions.csv.gz',index=False);pd.concat(im,ignore_index=True).to_csv(ROOT/'learned_inner_metrics.csv',index=False);dump(ROOT/'all_fit_results.json',results)
    res={(r['target'],r['detector'],r['method'],r['outer_fold']):r for r in results};foldrows=[];ths=[];scales=[];costs=[]
    for (target,det,name,of),p in out.groupby(['target','detector','method','outer_fold'],sort=False):
        r=res[target,det,name,of];foldrows.append({'target':target,'detector':det,'method':name,'seed':r['seed'],'outer_fold':of,**measure(p),'train_macro_AUC':r['train_macro_AUC'],'train_validation_gap':r['train_validation_gap'],'epoch':r.get('epoch'),'selected_C':r.get('selected_C')})
        ip=inner[(inner.target==target)&(inner.detector==det)&(inner.method==name)&(inner.outer_fold==of)];real=ip[ip.label==0];th=threshold(real.score.to_numpy());assert th==r['threshold'];assert not (ip.group==target).any()
        ths.append({k:r.get(k) for k in ['target','detector','method','seed','outer_fold','threshold','threshold_source','calibration_Real_n','calibration_FP','score_definition','epoch','selected_C']}|{'comparison':'score>threshold','target_FPR':.05,'inner_epochs':json.dumps(r.get('inner_epochs')),'source_file':'inner_oof_predictions.csv.gz','Real_IDs_sha256':hashlib.sha256('\n'.join(real.id).encode()).hexdigest()})
        for source,df in [('outer_test',p),('inner_OOF_calibration',ip)]:
            for group,part in df.groupby('group'):
                s=part.score.to_numpy();scales.append({'target':target,'detector':det,'method':name,'outer_fold':of,'source':source,'group':group,'n':len(s),'min':s.min(),'q05':np.quantile(s,.05),'median':np.median(s),'q95':np.quantile(s,.95),'max':s.max(),'threshold':th})
        om=r.get('outer_fit',{});costs.append({'target':target,'detector':det,'method':name,'seed':r['seed'],'outer_fold':of,'parameter_count':om.get('parameter_count',r.get('parameter_count')),'task_wall_seconds':r.get('task_wall_seconds'),'outer_fit_seconds':om.get('fit_seconds'),'peak_worker_RSS_MiB':r.get('peak_RSS_MiB'),'epoch':r.get('epoch'),'VAE_calls':0,'image_encoding_calls':0,'detector_forwards':0,'training_GPU_bytes':0})
    fm=pd.DataFrame(foldrows);fm.to_csv(ROOT/'fold_metrics.csv',index=False);pd.DataFrame(ths).to_csv(ROOT/'thresholds.csv',index=False);pd.DataFrame(scales).to_csv(ROOT/'score_scale_checks.csv',index=False);pd.DataFrame(costs).to_csv(ROOT/'costs.csv',index=False)
    ids=read(F/'development_ids.csv');bp=json.loads((ROOT/'bootstrap_provenance.json').read_text());assert sha(ROOT/'bootstrap_content_draws.npz')==bp['sha256'];archive=np.load(ROOT/'bootstrap_content_draws.npz',allow_pickle=True);ub=np.unique(ids.base_id);assert np.array_equal(archive['base_ids'],ub);draws=archive['group_multiplicities'];assert draws.shape==(2000,2010)
    metrics=[];cis=[];deltas=[];mean_deltas=[];seedrows=[];transfers=[];errorids=[];validrows=[];bootsave={'metric_names':np.array(KEYS)}
    for target in FAMILIES:
        ti=ids[ids.group.isin(['Real',target])].copy();n=len(ti);bases=ti.base_id.to_numpy();y=ti.label.to_numpy(int);w=draws[:,np.searchsorted(ub,bases)].astype(float);valid=(w[:,y==0].sum(1)>0)&(w[:,y==1].sum(1)>0)
        for rep in range(2000):validrows.append({'target':target,'replicate':rep,'weighted_Real_n':int(w[rep,y==0].sum()),'weighted_target_n':int(w[rep,y==1].sum()),'both_classes_valid':bool(valid[rep]),'resampled':False})
        for det in DETECTORS:
            points={};preds={};boot={}
            for name,part in out[(out.target==target)&(out.detector==det)].groupby('method',sort=False):
                p=part.set_index('id').loc[ti.id];assert len(p)==n and set(p.index)==set(ti.id);assert np.array_equal(p.label.to_numpy(),y) and np.array_equal(p.base_id.to_numpy(),bases);assert np.array_equal(p.prediction.to_numpy(),(p.score>p.threshold).to_numpy(int))
                aa=measure(p);fr=fm[(fm.target==target)&(fm.detector==det)&(fm.method==name)];point={'target':target,'detector':det,'method':name,'seed':int(p.seed.iloc[0]),'deterministic_reference':name not in [f'{v}_seed{s}' for v in LEARNED for s in CONFIG['seeds']],**aa,'fold_mean_AUC':float(fr.AUC.mean()),'fold_min_AUC':float(fr.AUC.min()),'merged_minus_fold_mean_AUC':aa['AUC']-float(fr.AUC.mean()),'mean_train_validation_gap':float(fr.train_validation_gap.mean())};metrics.append(point);points[name]=point;preds[name]=p.prediction.to_numpy(int)
                b,v=bootmetrics(y,p.score.to_numpy(),preds[name],w);assert np.array_equal(v,valid);boot[name]=b;bootsave[target+'__'+det+'__'+name]=b
                unit,_=bootmetrics(y,p.score.to_numpy(),preds[name],np.ones((1,n)));assert np.max(abs(unit[0]-np.array([aa[k] for k in KEYS])))<1e-12
                for j,k in enumerate(KEYS):cis.append({'target':target,'detector':det,'method':name,'metric':k,'point':point[k],**interval(b[:,j])})
            assert len(points)==21
            for a,b in pairs():
                for j,k in enumerate(KEYS):deltas.append({'target':target,'detector':det,'candidate':a,'reference':b,'metric':k,'delta':points[a][k]-points[b][k],**interval(boot[a][:,j]-boot[b][:,j])})
                old=preds[b]==y;new=preds[a]==y
                for group in ['All','Real',target]:
                    mask=np.ones(n,bool) if group=='All' else ti.group.to_numpy()==group;co=mask&~old&new;ad=mask&old&~new;transfers.append({'target':target,'detector':det,'candidate':a,'reference':b,'group':group,'corrected_errors':int(co.sum()),'introduced_errors':int(ad.sum()),'net_corrected':int(co.sum()-ad.sum()),'both_wrong':int((mask&~old&~new).sum())})
                for i in np.flatnonzero(old!=new):errorids.append({'target':target,'detector':det,'candidate':a,'reference':b,'group':ti.iloc[i].group,'id':ti.iloc[i].id,'base_id':bases[i],'change':'corrected' if new[i] else 'introduced','candidate_prediction':int(preds[a][i]),'reference_prediction':int(preds[b][i])})
            mp={};mb={}
            for v in LEARNED+['Hx_LR','Old_Cfull_R_tuned','B0_raw']:
                names=[f'{v}_seed{s}' for s in CONFIG['seeds']] if v in LEARNED else [v];mb[v]=np.mean([boot[name] for name in names],axis=0);mp[v]={k:float(np.mean([points[name][k] for name in names])) for k in KEYS}
                for k in KEYS+['FP','TP','fold_mean_AUC','fold_min_AUC','mean_train_validation_gap','merged_minus_fold_mean_AUC']:
                    vs=[points[name][k] for name in names];seedrows.append({'target':target,'detector':det,'model':v,'metric':k,'mean':float(np.mean(vs)),'min':float(min(vs)),'max':float(max(vs)),'sample_SD':float(np.std(vs,ddof=1)) if len(vs)>1 else 0,'interpretation':'mean of metrics, not ensemble; LR/raw single deterministic reference'})
            for a,b in PAIR_NAMES:
                for j,k in enumerate(KEYS):mean_deltas.append({'target':target,'detector':det,'candidate':a,'reference':b,'metric':k,'delta':mp[a][k]-mp[b][k],**interval(mb[a][:,j]-mb[b][:,j])})
            for seed in CONFIG['seeds']:
                names=[f'S_R_seed{seed}',f'S_X_seed{seed}',f'D_R_seed{seed}',f'D_X_seed{seed}'];bb=boot[names[0]]-boot[names[1]]-boot[names[2]]+boot[names[3]]
                for j,k in enumerate(KEYS):deltas.append({'target':target,'detector':det,'candidate':f'interaction_seed{seed}','reference':'zero','metric':k,'delta':points[names[0]][k]-points[names[1]][k]-points[names[2]][k]+points[names[3]][k],**interval(bb[:,j])})
            bb=mb['S_R']-mb['S_X']-mb['D_R']+mb['D_X']
            for j,k in enumerate(KEYS):mean_deltas.append({'target':target,'detector':det,'candidate':'interaction','reference':'zero','metric':k,'delta':mp['S_R'][k]-mp['S_X'][k]-mp['D_R'][k]+mp['D_X'][k],**interval(bb[:,j])})
            print('ANALYZED',target,det,flush=True)
    for filename,rows in [('metrics.csv',metrics),('metric_intervals.csv',cis),('paired_deltas.csv',deltas),('seed_mean_paired_deltas.csv',mean_deltas),('seed_summary.csv',seedrows),('error_transfers.csv',transfers),('error_transfer_ids.csv.gz',errorids),('bootstrap_task_validity.csv',validrows)]:pd.DataFrame(rows).to_csv(ROOT/filename,index=False)
    np.savez_compressed(ROOT/'bootstrap_metrics.npz',**bootsave)
    dump(ROOT/'analysis_summary.json',{'status':'COMPLETE','target_tasks':3,'detectors':3,'methods_each':21,'MLP_seeds':CONFIG['seeds'],'bootstrap_replicates':2000,'invalid_task_replicates':int(sum(not r['both_classes_valid'] for r in validrows)),'bootstrap_draws_sha256':sha(ROOT/'bootstrap_content_draws.npz'),'outer_rows':len(out),'inner_rows':len(inner),'seconds':time.time()-t,'uncertainty':'fixed OOF content only; no retraining/selection uncertainty','task_grand_mean_reported':False,'external_test_calls':0})
if __name__=='__main__':main()
