from j01_common import *
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import defaultdict
METRICS=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']
def measure(y,s,t,w=None):
    y=np.asarray(y);s=np.asarray(s);p=s>t;w=np.ones(len(y)) if w is None else np.asarray(w)
    tn=float(w[(y==0)&~p].sum());fp=float(w[(y==0)&p].sum());fn=float(w[(y==1)&~p].sum());tp=float(w[(y==1)&p].sum())
    nr=tn+fp;nf=fn+tp;tnr=tn/nr if nr else np.nan;tpr=tp/nf if nf else np.nan
    return dict(AUC=roc_auc_score(y,s,sample_weight=w) if nr and nf else np.nan,ACC=(tn+tp)/(nr+nf) if nr+nf else np.nan,BACC=(tnr+tpr)/2,TNR=tnr,TPR=tpr,FPR=1-tnr,precision=tp/(tp+fp) if tp+fp else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,TN=tn,FP=fp,FN=fn,TP=tp,N=len(y),real_n=int((y==0).sum()),fake_n=int((y==1).sum()))
def threshold(real):
    r=np.sort(real);return float(r[len(r)-1-int(np.floor(.05*len(r)))])
def weighted_auc(y,s,w):
    order=np.argsort(s,kind='stable');ss=s[order];yy=y[order];starts=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1]
    v=w[:,order].astype(np.float64);pos=np.add.reduceat(v*yy[None,:],starts,axis=1);neg=np.add.reduceat(v*(1-yy)[None,:],starts,axis=1)
    nr=neg.sum(1);nf=pos.sum(1)
    with np.errstate(invalid='ignore',divide='ignore'):return (pos*(np.cumsum(neg,1)-neg*.5)).sum(1)/(nr*nf)
def interval(v):
    v=np.asarray(v);good=v[np.isfinite(v)]
    return dict(low=float(np.quantile(good,.025)) if len(good) else None,high=float(np.quantile(good,.975)) if len(good) else None,invalid=int(len(v)-len(good)))
def math_check():
    y=np.array([0,1,0,1,0,1]);s=np.array([0.,0.,2.,3.,2.,-1.]);w=np.array([[1,2,1,3,1,2],[0,1,2,1,1,2]])
    assert np.allclose(weighted_auc(y,s,w),[roc_auc_score(y,s,sample_weight=a) for a in w],atol=1e-12)
    m=measure(y,s,0);assert m['TN']==1 and m['FP']==2 and m['FN']==2 and m['TP']==1 and m['BACC']==(m['TNR']+m['TPR'])/2
    dump(ROOT/'metric_math_validation.json',dict(tied_score_weighted_AUC_vs_sklearn=True,strict_greater_threshold_and_confusion_counts=True,synthetic_only=True))
def main():
    check_lock();math_check();start=time.time();status('ANALYZING')
    rows=records();n=len(rows);gen=np.array([r['generator'] for r in rows]);split=np.array([r['split'] for r in rows]);y=np.array([r['label'] for r in rows])
    im=readcsv(ROOT/'image_manifest.csv');image={(r['id'],int(r['q'])):r for r in im}
    valid=np.ones(n,dtype=bool)
    for det in DETS:valid&=np.load(ROOT/'features'/det/'valid.npy')
    for i,r in enumerate(rows):valid[i]&=all(image[(r['id'],q)]['success']=='True' for q in QUALITIES)
    np.save(ROOT/'common_valid.npy',valid)
    writecsv(ROOT/'common_coverage.csv',[dict(split=sp,generator=g,label=int(label),planned=int(((split==sp)&(gen==g)&(y==label)).sum()),valid=int((valid&(split==sp)&(gen==g)&(y==label)).sum())) for sp in sorted(set(split)) for g in sorted(set(gen[split==sp])) for label in [0,1]])
    writecsv(ROOT/'excluded_from_main.csv',[dict(id=r['id'],split=r['split'],generator=r['generator'],label=r['label'],reason='at_least_one_quality_or_detector_failed; see image and feature journals') for i,r in enumerate(rows) if not valid[i]],['id','split','generator','label','reason'])
    ext=np.flatnonzero(valid&(split=='external'));dev=np.flatnonzero(valid&(split=='development'));generators=sorted(set(gen[ext]));devgens=sorted(set(gen[dev][y[dev]==1]));assert len(generators)==17
    comp=np.array([r['component_id'] for r in rows]);order=np.unique(comp[ext]);ci=np.searchsorted(order,comp[ext]);rng=np.random.default_rng(20261026)
    wc=rng.multinomial(len(order),np.full(len(order),1/len(order)),size=2000).astype(np.uint16);weights=wc[:,ci]
    np.save(ROOT/'bootstrap_component_order.npy',order);np.save(ROOT/'bootstrap_component_weights.npy',wc)
    dump(ROOT/'bootstrap_provenance.json',dict(seed=20261026,replicates=2000,unit='external_content_component',components=len(order),same_weights_all_detectors_qualities=True,weights_sha256=sha(ROOT/'bootstrap_component_weights.npy')))
    devtexture=np.array([float(image[(rows[i]['id'],0)]['texture']) for i in dev]);edges=np.quantile(devtexture,[.25,.5,.75]);dump(ROOT/'texture_bins.json',dict(source='development source images only',edges=edges.tolist()))
    cellkeys={}
    for mode in ['format_resolution_texture','format_quantization_resolution_texture']:
        keys=[]
        for i in ext:
            m=image[(rows[i]['id'],0)];area=int(m['width'])*int(m['height']);res=0 if area<256**2 else 1 if area<512**2 else 2 if area<1024**2 else 3
            key=(gen[i],m['source_format'],res,int(np.searchsorted(edges,float(m['texture']))))
            if 'quantization' in mode:key=key+(m.get('source_quantization','not_observed'),m.get('source_sampling','unknown'))
            keys.append(key)
        cells=defaultdict(list)
        for j,k in enumerate(keys):cells[k].append(j)
        cellkeys[mode]=[(k,np.array(js)) for k,js in cells.items() if min(np.bincount(y[ext[np.array(js)]],minlength=2))>=20]
    calibration=[];point=[];fliprows=[];trajectory=[];curves=[];bootstrap=[];controlled=[];stable=[]
    allbootstrap={}
    for det in DETS:
        print('ANALYZE',det,flush=True)
        h=np.load(ROOT/'features'/det/'features.npy',mmap_mode='r');z=np.load(ROOT/'features'/det/'logits.npy',mmap_mode='r')
        oldthr=[r for r in readcsv(A01/'prior_b0_threshold_catalog.csv') if r['detector']==det]
        assert len(oldthr)==5
        for qj,q in enumerate(QUALITIES):
            dz=np.asarray(z[:,qj],dtype=np.float64)-np.asarray(z[:,0],dtype=np.float64)
            hx=np.asarray(h[:,0],dtype=np.float64);hq=np.asarray(h[:,qj],dtype=np.float64)
            cosine=1-(hx*hq).sum(1)/np.maximum(np.linalg.norm(hx,axis=1)*np.linalg.norm(hq,axis=1),1e-30)
            relative=np.linalg.norm(hq-hx,axis=1)/np.maximum(np.linalg.norm(hx,axis=1),1e-30)
            for i in np.flatnonzero(valid):
                m=image[(rows[i]['id'],q)]
                trajectory.append(dict(id=rows[i]['id'],split=split[i],generator=gen[i],label=int(y[i]),component_id=comp[i],detector=det,q=q,logit=float(z[i,qj]),baseline_logit=float(z[i,0]),delta_z=float(dz[i]),cosine_distance=float(cosine[i]),relative_L2=float(relative[i]),mae=float(m['mae']),rmse=float(m['rmse']),psnr=float(m['psnr']),high_frequency_ratio=float(m['processed_high_frequency_ratio']),block_boundary_gradient=float(m['block_boundary_gradient'])))
            for sp,ids in [('development',dev),('external',ext)]:
                gs=sorted(set(gen[ids][y[ids]==1])) if sp=='development' else generators
                groups=[('ALL',ids)]+[(g,ids[(y[ids]==0)|(gen[ids]==g)]) if sp=='development' else (g,ids[gen[ids]==g]) for g in gs]
                for g,ix in groups:
                    for label in [0,1]:
                        jj=ix[y[ix]==label]
                        for name,arr in [('logit',np.asarray(z[:,qj])),('delta_z',dz),('cosine_distance',cosine),('relative_L2',relative)]:
                            a=arr[jj];curves.append(dict(detector=det,q=q,split=sp,generator=g,label=label,signal=name,N=len(a),mean=float(np.mean(a)),std=float(np.std(a)),p10=float(np.quantile(a,.1)),p25=float(np.quantile(a,.25)),median=float(np.median(a)),p75=float(np.quantile(a,.75)),p90=float(np.quantile(a,.9))))
                for view,t in [(r['outer_fold'],float(r['threshold'])) for r in oldthr]+[('default_0',0.)]:
                    op='fixed_probability_0.5' if view=='default_0' else 'frozen_dev_fpr5_same_threshold_all_q'
                    entries=[]
                    for g,ix in groups:
                        m=measure(y[ix],np.asarray(z[ix,qj]),t);entries.append(dict(detector=det,q=q,split=sp,method='native_head',operating_point=op,threshold_view=str(view),threshold=t,threshold_source='fixed_logit0' if view=='default_0' else 'A01 prior_b0_threshold_catalog.csv',generator=g,**m))
                        pred=np.asarray(z[ix,qj])>t;prev=np.asarray(z[ix,0])>t
                        fliprows.append(dict(detector=det,q=q,split=sp,generator=g,threshold_view=str(view),operating_point=op,N=len(ix),real_to_fake=int(((y[ix]==0)&~prev&pred).sum()),fake_to_real=int(((y[ix]==1)&prev&~pred).sum()),corrected_errors=int(((prev!=y[ix])&(pred==y[ix])).sum()),new_errors=int(((prev==y[ix])&(pred!=y[ix])).sum())))
                    macro=dict(detector=det,q=q,split=sp,method='native_head',operating_point=op,threshold_view=str(view),threshold=t,threshold_source=entries[0]['threshold_source'],generator='MACRO',**{k:float(np.mean([e[k] for e in entries[1:]])) for k in METRICS})
                    worst=min(entries[1:],key=lambda a:a['BACC']);entries.append(dict(worst,generator='WORST',worst_generator=worst['generator']))
                    point+=entries+[macro]
            if q==0:continue
            dev_auc=float(np.mean([roc_auc_score(y[dev[(y[dev]==0)|(gen[dev]==g)]],dz[dev[(y[dev]==0)|(gen[dev]==g)]]) for g in devgens]))
            direction=1 if dev_auc>=.5 else -1;score=direction*dz;t=threshold(score[dev[y[dev]==0]])
            calibration.append(dict(detector=det,q=q,method='delta_z_diagnostic',direction=direction,threshold=t,development_macro_AUC_before_direction=dev_auc,threshold_source='full fixed development Real only; direction from development three-generator equal macro AUC',calibration_real_N=int((y[dev]==0).sum()),external_labels_used=False))
            entries=[];auc_replicates=[];gap_replicates=[]
            for g in ['ALL']+generators:
                jj=np.arange(len(ext)) if g=='ALL' else np.flatnonzero(gen[ext]==g);ix=ext[jj];yy=y[ix];ss=score[ix];d=dz[ix];w=weights[:,jj]
                m=measure(yy,ss,t);entries.append(dict(detector=det,q=q,split='external',method='delta_z_diagnostic',operating_point='development_calibrated_response_fpr5',threshold_view='full_development_calibration',threshold=t,threshold_source='calibration.csv',direction=direction,generator=g,**m))
                aucs=[];gaps=[]
                for offset in range(0,2000,64):
                    ww=w[offset:offset+64];aucs.extend(weighted_auc(yy,ss,ww))
                    wr=ww[:,yy==0].sum(1);wf=ww[:,yy==1].sum(1)
                    with np.errstate(invalid='ignore',divide='ignore'):gg=(ww[:,yy==1]*d[None,yy==1]).sum(1)/wf-(ww[:,yy==0]*d[None,yy==0]).sum(1)/wr
                    gaps.extend(gg)
                av=np.array(aucs);gv=np.array(gaps);bootstrap.append(dict(detector=det,q=q,generator=g,signal='development_oriented_delta_z_AUC',point=m['AUC'],**interval(av)))
                bootstrap.append(dict(detector=det,q=q,generator=g,signal='raw_delta_z_mean_fake_minus_real',point=float(d[yy==1].mean()-d[yy==0].mean()),**interval(gv)))
                if g!='ALL':auc_replicates.append(av);gap_replicates.append(gv)
            macro=dict(detector=det,q=q,split='external',method='delta_z_diagnostic',operating_point='development_calibrated_response_fpr5',threshold_view='full_development_calibration',threshold=t,threshold_source='calibration.csv',direction=direction,generator='MACRO',**{k:float(np.mean([e[k] for e in entries[1:]])) for k in METRICS})
            point+=entries+[macro]
            macrorep=np.mean(auc_replicates,axis=0);intv=interval(macrorep);npositive=sum(e['AUC']>.5 for e in entries[1:]);allbootstrap[(det,q)]=macrorep
            bootstrap.append(dict(detector=det,q=q,generator='MACRO',signal='development_oriented_delta_z_AUC',point=macro['AUC'],**intv))
            stable.append(dict(detector=det,q=q,direction=direction,macro_response_AUC=macro['AUC'],CI_low=intv['low'],CI_high=intv['high'],generators_AUC_above_half=npositive,total_generators=17,unadjusted_cross_generator_criterion_met=bool(npositive>=14 and intv['low']>.5),interpretation='unadjusted exploratory; coding history control and coverage also required'))
            for mode,cells in cellkeys.items():
                pergen=defaultdict(list);weightsgen=defaultdict(list);repgen=defaultdict(list);coverage=defaultdict(set)
                for key,jj in cells:
                    yy=y[ext[jj]];ss=score[ext[jj]];cw=float(min(np.bincount(yy,minlength=2)));a=roc_auc_score(yy,ss);rep=[]
                    for off in range(0,2000,64):rep.extend(weighted_auc(yy,ss,weights[off:off+64,jj]))
                    pergen[key[0]].append(a);weightsgen[key[0]].append(cw);repgen[key[0]].append(rep);coverage[key[0]].update(jj.tolist())
                for g in pergen:
                    ww=np.array(weightsgen[g]);aa=float(np.average(pergen[g],weights=ww));rr=np.average(np.array(repgen[g]),axis=0,weights=ww);jj=np.array(sorted(coverage[g]))
                    controlled.append(dict(detector=det,q=q,control=mode,generator=g,AUC=aa,**interval(rr),common_cells=len(pergen[g]),covered_real=int((y[ext[jj]]==0).sum()),covered_fake=int((y[ext[jj]]==1).sum()),scope='within-stratum AUC weighted by min(real_n,fake_n); minimum20 per class per cell; unknown earlier coding history remains'))
                if pergen:
                    values=[r for r in controlled if r['detector']==det and r['q']==q and r['control']==mode and r['generator']!='MACRO']
                    reps=[np.average(np.array(repgen[g]),axis=0,weights=np.array(weightsgen[g])) for g in pergen]
                    controlled.append(dict(detector=det,q=q,control=mode,generator='MACRO',AUC=float(np.mean([r['AUC'] for r in values])),**interval(np.nanmean(reps,axis=0)),covered_generators=len(values),covered_real=sum(r['covered_real'] for r in values),covered_fake=sum(r['covered_fake'] for r in values),scope='available-common-support generators only; not full17 macro when coverage<17'))
    writecsv(ROOT/'calibration.csv',calibration);writecsv(ROOT/'operating_metrics.csv',point);writecsv(ROOT/'prediction_flips.csv',fliprows);writecsv(ROOT/'per_image_trajectories.csv',trajectory);writecsv(ROOT/'trajectory_distribution.csv',curves);writecsv(ROOT/'trajectory_intervals.csv',bootstrap);writecsv(ROOT/'controlled_response_AUC.csv',controlled);writecsv(ROOT/'stability_assessment.csv',stable)
    # Save means of existing threshold-view metrics; their confusion counts are means, not integers.
    groups=defaultdict(list)
    for r in point:groups[(r['detector'],r['q'],r['split'],r['method'],r['operating_point'],r['generator'])].append(r)
    agg=[]
    for key,rr in groups.items():
        e=dict(zip(['detector','q','split','method','operating_point','generator'],key));e['threshold_views']=len(rr)
        for k in METRICS+['TN','FP','FN','TP']:
            if all(k in r for r in rr):e[k+'_mean']=float(np.mean([r[k] for r in rr]))
        agg.append(e)
    writecsv(ROOT/'metrics_summary.csv',agg)
    # Plot unadjusted external trajectories with between-image interquartile bands.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=ROOT/'plots';plots.mkdir(exist_ok=True)
    for signal in ['delta_z','cosine_distance','relative_L2']:
        fig,axs=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
        for ax,det in zip(axs.flat,DETS):
            for label,color,name in [(0,'#2864a4','Real'),(1,'#ca5a36','Fake')]:
                rr=[r for r in curves if r['detector']==det and r['split']=='external' and r['generator']=='ALL' and r['signal']==signal and r['label']==label];rr=sorted(rr,key=lambda r:QUALITIES.index(r['q']))
                ax.plot(range(6),[r['median'] for r in rr],marker='o',color=color,label=name);ax.fill_between(range(6),[r['p25'] for r in rr],[r['p75'] for r in rr],color=color,alpha=.15)
            ax.set(title=det.upper(),xticks=range(6),xticklabels=['x','95','90','80','60','40'],xlabel='JPEG quality (independent encoding)',ylabel=signal);ax.legend();ax.grid(alpha=.2)
        fig.suptitle('External fixed sample: median and image IQR (not a confidence interval)');fig.savefig(plots/(signal+'.png'),dpi=170);plt.close(fig)
    for det in DETS:
        fig,axs=plt.subplots(4,5,figsize=(17,11),constrained_layout=True)
        for ax,g in zip(axs.flat,generators):
            for label,color in [(0,'#2864a4'),(1,'#ca5a36')]:
                rr=sorted([r for r in curves if r['detector']==det and r['split']=='external' and r['generator']==g and r['signal']=='delta_z' and r['label']==label],key=lambda r:QUALITIES.index(r['q']))
                ax.plot(range(6),[r['median'] for r in rr],marker='.',color=color);ax.fill_between(range(6),[r['p25'] for r in rr],[r['p75'] for r in rr],color=color,alpha=.12)
            ax.set(title=g,xticks=range(6),xticklabels=['x','95','90','80','60','40']);ax.grid(alpha=.2)
        for ax in list(axs.flat)[17:]:ax.axis('off')
        fig.suptitle(det.upper()+': delta logit median/IQR by generator; blue Real, orange Fake');fig.savefig(plots/(det+'_per_generator_delta_z.png'),dpi=150);plt.close(fig)
    text=['# J01 JPEG质量响应轨迹结果','全部推理和统计在服务器完成。未训练新网络；本轮为固定抽样的机制探索。','## 实际范围',f'计划开发2257图、外部6800图；共同有效开发{len(dev)}图、外部{len(ext)}图。失败/排除见common_coverage.csv与excluded_from_main.csv。','## 未控制编码等属性的响应稳定性','下表方向仅由开发集冻结。判据为至少14/17生成器方向AUC>0.5，且宏AUC组件bootstrap95%区间下界>0.5。所有Q完整报告；满足此判据不等于排除了编码混杂或已证明通用生成机制。','|Detector|Q|Direction|Macro response AUC|95% CI|Generators > .5|Criterion|','|---|---|---|---|---|---|---|']
    for r in stable:text.append(f"|{r['detector']}|{r['q']}|{r['direction']}|{r['macro_response_AUC']:.4f}|[{r['CI_low']:.4f},{r['CI_high']:.4f}]|{r['generators_AUC_above_half']}/17|{r['unadjusted_cross_generator_criterion_met']}|")
    text+=['## 编码、尺寸、纹理控制后的共同支持','controlled_response_AUC.csv单独列同层AUC、区间、真假覆盖及生成器覆盖；不具共同支持的生成器不补算成稳定。即使控制可观测属性，原始完整压缩历史仍未知。','## 多指标与阈值','operating_metrics.csv为逐阈值视图精确混淆矩阵和AUC/ACC/BACC/TNR/TPR/FPR/precision/F1；metrics_summary.csv为多阈值视图指标均值。原鉴伪器五份开发阈值在所有Q保持不变，固定概率0.5另列；响应诊断的方向/数值阈值见calibration.csv。所有判假符号均为严格>。','## 图与逐图数据','per_image_trajectories.csv保留每图曲线；trajectory_distribution.csv保留分位数；prediction_flips.csv保留错误修正与新增错误；plots/同时列总体及17生成器图。IQR不是置信区间。','## 结论边界','基准已见、外部为固定样本；本轮可检验所选检测器和样本中的响应差异，不能证明所有真假图都有相同规律。方向和校准来自开发集；测试没有挑方向/阈值/Q。多个探索性比较未校正，bootstrap仅反映内容抽样，未知历史、有限共同支持、训练/校准不确定性仍是限制。']
    (ROOT/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    dump(ROOT/'analysis_summary.json',dict(status='COMPLETE',development_valid=len(dev),external_valid=len(ext),planned_N=n,common_excluded=int((~valid).sum()),bootstrap_replicates=2000,seconds=time.time()-start,all_metrics_and_confusion=True))
    print('ANALYSIS_COMPLETE',flush=True)
if __name__=='__main__':main()
