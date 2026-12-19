from j02_common import *
from j02_fit import makefeatures,shape,metric,getj01
import numpy as np,joblib
from sklearn.metrics import roc_auc_score,r2_score
from collections import defaultdict
import bisect

MS=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']

def interval(a):
    a=np.asarray(a);a=a[np.isfinite(a)]
    return (float(np.quantile(a,.025)),float(np.quantile(a,.975))) if len(a) else (np.nan,np.nan)

def bootmetrics(y,s,t,w):
    order=np.argsort(s,kind='stable');ss=s[order];yy=y[order];starts=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1]
    pred=(s>t);out=defaultdict(list)
    for off in range(0,len(w),64):
        ww=w[off:off+64].astype(float);v=ww[:,order]
        pos=np.add.reduceat(v*yy[None,:],starts,axis=1);neg=np.add.reduceat(v*(1-yy)[None,:],starts,axis=1)
        nr=neg.sum(1);nf=pos.sum(1);tn=(ww*((y==0)&~pred)[None,:]).sum(1);tp=(ww*((y==1)&pred)[None,:]).sum(1)
        with np.errstate(invalid='ignore',divide='ignore'):
            auc=(pos*(np.cumsum(neg,1)-neg*.5)).sum(1)/(nr*nf);tnr=tn/nr;tpr=tp/nf
            vals=dict(AUC=auc,ACC=(tn+tp)/(nr+nf),BACC=(tnr+tpr)/2,TNR=tnr,TPR=tpr,FPR=1-tnr)
        for k,vv in vals.items():out[k].extend(vv)
    return {k:np.array(v) for k,v in out.items()}

def match(y,z,gen,caliper):
    pairs=[];coverage=[]
    for g in sorted(set(gen)):
        real=sorted((float(z[i]),int(i)) for i in np.flatnonzero((gen==g)&(y==0)))
        fak=sorted((float(z[i]),int(i)) for i in np.flatnonzero((gen==g)&(y==1)))
        pp=[]
        for score,i in fak:
            j=bisect.bisect_left(real,(score,-1));choices=[k for k in [j-1,j] if 0<=k<len(real)]
            if not choices:continue
            k=min(choices,key=lambda k:(abs(real[k][0]-score),real[k][1]))
            if abs(real[k][0]-score)<=caliper:
                sr,ri=real.pop(k);pp.append((g,ri,i,abs(sr-score)))
        coverage.append(dict(generator=g,pairs=len(pp),eligible_for_summary=len(pp)>=CONFIG['matched_min_pairs'],source_real=int(((gen==g)&(y==0)).sum()),source_fake=int(((gen==g)&(y==1)).sum()),caliper=caliper))
        pairs+=pp
    return pairs,coverage

def main():
    checklock();start=time.time();status('ANALYSIS');assert (ROOT/'fit_freeze.json').exists()
    rr,jzs,jvalid=getj01();allrows=rows(ROOT/'genimage_manifest.jsonl');gvalid=np.ones(len(allrows),bool);gzs={};gfull={}
    for d in DETS:
        p=ROOT/'logits'/d;meta=json.loads((p/'completion.json').read_text());assert sha(p/'logits.npy')==meta['logits_sha256'] and sha(p/'full.npy')==meta['full_sha256']
        gzs[d]=np.load(p/'logits.npy').astype(float);gfull[d]=np.load(p/'full.npy').astype(float);gvalid&=np.isfinite(gzs[d]).all((1,2))&np.isfinite(gfull[d]).all(1)
    ai=np.flatnonzero(jvalid&np.array([r['split']=='external' for r in rr]));gi=np.flatnonzero(gvalid)
    datasets=[('AIGCDetectBenchmark','source',[rr[i] for i in ai],{d:jzs[d][ai] for d in DETS},None)]
    a_full={}
    for d in DETS:
        p=A01/'features'/d/'raw_logits.npy';meta=json.loads((p.parent/'summary.json').read_text());assert sha(p)==meta['raw_array_sha256']
        raw=np.load(p,mmap_mode='r');a_full[d]=np.asarray(raw[[int(rr[i]['a01_index']) for i in ai],3],float)
        assert np.allclose(raw[[int(rr[i]['a01_index']) for i in ai],0],jzs[d][ai,0],atol=1e-5,rtol=1e-5)
    datasets[0]=(*datasets[0][:4],a_full)
    for c,cond in enumerate(CONFIG['genimage_conditions']):datasets.append(('GenImage',cond,[allrows[i] for i in gi],{d:gzs[d][gi,c] for d in DETS},{d:gfull[d][gi,c] for d in DETS}))
    devimg={r['id']:r for r in csvread(J01/'image_manifest.csv') if r['q']=='0'}
    roles={r['id']:r['role'] for r in csvread(ROOT/'development_split.csv')}
    texture_edges=np.quantile([float(devimg[r['id']]['texture']) for r in rr if r['split']=='development' and roles[r['id']]=='fit'],[.25,.5,.75])
    metrics=[];diffs=[];flip=[];shrinks=[];matched=[];matchcov=[];matchpairs=[];controlled=[];curves=[];coverage=[];scores_archive=[]
    devshrink=[]
    for det in DETS:
        payload=joblib.load(ROOT/'models'/det/'probes.joblib');z=jzs[det]
        for role in ['fit','validation','calibration']:
            ii=np.array([i for i,r in enumerate(rr) if r['split']=='development' and roles[r['id']]==role and jvalid[i]])
            for j,q in enumerate(QS[1:]):
                pred=z[ii,0]*payload['affine'][0,j]+payload['affine'][1,j]
                for lab in [-1,0,1]:
                    mask=np.ones(len(ii),bool) if lab==-1 else np.array([rr[i]['label']==lab for i in ii]);ix=ii[mask]
                    devshrink.append(dict(detector=det,role=role,q=q,label=lab,N=len(ix),R2_logit=r2_score(z[ix,j+1],pred[mask]),R2_delta=r2_score(z[ix,j+1]-z[ix,0],pred[mask]-z[ix,0]),RMSE=float(np.sqrt(np.mean((z[ix,j+1]-pred[mask])**2)))))
    writecsv(ROOT/'shrinkage_development.csv',devshrink)
    outpred=ROOT/'predictions';outpred.mkdir(exist_ok=True)
    plotdata={}
    for dataset,cond,rs,zs,fulls in datasets:
        y=np.array([r['label'] for r in rs]);gen=np.array([r['generator'] for r in rs]);comp=np.array([r['component_id'] for r in rs]);ug=np.unique(comp);ci=np.searchsorted(ug,comp)
        rng=np.random.default_rng(CONFIG['seed']);cw=rng.multinomial(len(ug),np.full(len(ug),1/len(ug)),size=CONFIG['bootstrap']).astype(np.uint16);weights=cw[:,ci]
        provenance=ROOT/'bootstrap'/f'{dataset}_{cond}';provenance.mkdir(parents=True,exist_ok=True);np.save(provenance/'components.npy',ug);np.save(provenance/'weights.npy',cw)
        gens=sorted(set(gen));groups=[('ALL',np.arange(len(y)))]+[(g,np.flatnonzero(gen==g)) for g in gens]
        scope=dict(dataset=dataset,condition=cond)
        coverage.append(dict(**scope,planned=len(rr)-sum(r['split']=='development' for r in rr) if dataset=='AIGCDetectBenchmark' else len(allrows),valid=len(rs),unique_components=len(ug),excluded=(6800-len(rs)) if dataset=='AIGCDetectBenchmark' else len(allrows)-len(rs),A01_overlap_entries=sum(bool(r.get('A01_overlap')) for r in rs)))
        for det in DETS:
            print('ANALYZE',dataset,cond,det,round(time.time()-start,1),flush=True)
            z=zs[det];payload=joblib.load(ROOT/'models'/det/'probes.joblib');fx=makefeatures(z,payload['affine'])
            scores={'native_aligned':z[:,0],'native_full':fulls[det]}
            for name,(sc,mo) in payload['models'].items():scores[name]=mo.decision_function(sc.transform(fx[name]))
            prediction=dict(ids=np.array([r['id'] for r in rs]),label=y,generator=gen,component_id=comp,z=z,**scores)
            np.savez_compressed(outpred/f'{dataset}_{cond}_{det}.npz',**prediction)
            metricmap={};repmap={}
            for name,s in scores.items():
                for op,t in [('dev_fpr5',payload['thresholds'][name]),('fixed_probability_0.5',0.)]:
                    es=[]
                    for g,ix in groups:
                        m=metric(y[ix],s[ix],t);r=dict(**scope,detector=det,method=name,operating_point=op,generator=g,threshold=float(t),threshold_source=payload['threshold_sources'][name] if op=='dev_fpr5' else 'fixed decision/logit0; probability0.5',**m)
                        metrics.append(r);metricmap[name,op,g]=r
                        if g!='ALL':es.append(r)
                        if op=='dev_fpr5' and name!='native_full':repmap[name,g]=bootmetrics(y[ix],s[ix],t,weights[:,ix])
                    macro=dict(**scope,detector=det,method=name,operating_point=op,generator='MACRO',threshold=float(t),threshold_source=payload['threshold_sources'][name] if op=='dev_fpr5' else 'fixed decision/logit0; probability0.5',N=sum(r['N'] for r in es),real_N=sum(r['real_N'] for r in es),fake_N=sum(r['fake_N'] for r in es),**{k:float(np.mean([r[k] for r in es])) for k in MS})
                    metrics.append(macro);metricmap[name,op,'MACRO']=macro
                    worst=min(es,key=lambda r:r['BACC']);metrics.append(dict(worst,generator='WORST',worst_generator=worst['generator']))
                    for base in ['native_aligned','LR_zx']:
                        if name==base:continue
                        bp=scores[base]> (payload['thresholds'][base] if op=='dev_fpr5' else 0.);pred=s>t
                        for g,ix in groups:
                            yy=y[ix];a=bp[ix];b=pred[ix]
                            cf=int(((yy==1)&~a&b).sum());cr=int(((yy==0)&a&~b).sum());nf=int(((yy==1)&a&~b).sum());nr=int(((yy==0)&~a&b).sum())
                            flip.append(dict(**scope,detector=det,method=name,baseline=base,operating_point=op,generator=g,corrected_FN=cf,corrected_FP=cr,new_FN=nf,new_FP=nr,corrected_total=cf+cr,new_total=nf+nr,net_corrected=cf+cr-nf-nr))
                if name!='native_full':
                    for k in ['AUC','ACC','BACC','TNR','TPR','FPR']:
                        repmap[name,'MACRO']=repmap.get((name,'MACRO'),{})
                        repmap[name,'MACRO'][k]=np.mean([repmap[name,g][k] for g in gens],axis=0)
            for name in scores:
                if name=='native_full':continue
                for base in ['native_aligned','LR_zx']:
                    if name==base:continue
                    for g in ['ALL',*gens,'MACRO']:
                        for k in ['AUC','ACC','BACC','TNR','TPR','FPR']:
                            a=metricmap[name,'dev_fpr5',g][k];b=metricmap[base,'dev_fpr5',g][k];rep=repmap[name,g][k]-repmap[base,g][k];lo,hi=interval(rep)
                            diffs.append(dict(**scope,detector=det,method=name,baseline=base,generator=g,metric=k,point=float(a-b),low=lo,high=hi,bootstrap=CONFIG['bootstrap'],unit='shared content components',calibration_uncertainty_included=False,multiple_comparison_adjusted=False))
            # Frozen affine shrink approximation: its parameters never use external labels.
            for j,q in enumerate(QS[1:]):
                pred=z[:,0]*payload['affine'][0,j]+payload['affine'][1,j];delta=z[:,j+1]-z[:,0];pd=pred-z[:,0]
                for g,ix in groups:
                    for lab in [-1,0,1]:
                        ii=ix if lab==-1 else ix[y[ix]==lab]
                        if not len(ii):continue
                        residual=z[ii,j+1]-pred[ii]
                        shrinks.append(dict(**scope,detector=det,q=q,generator=g,label=lab,N=len(ii),a=float(payload['affine'][0,j]),b=float(payload['affine'][1,j]),R2_logit=r2_score(z[ii,j+1],pred[ii]) if len(ii)>1 else np.nan,R2_delta=r2_score(delta[ii],pd[ii]) if len(ii)>1 else np.nan,RMSE=float(np.sqrt(np.mean(residual**2))),residual_mean=float(residual.mean()),delta_positive_rate=float((delta[ii]>0).mean()),delta_negative_rate=float((delta[ii]<0).mean())))
                for lab in [0,1]:
                    a=delta[y==lab];curves.append(dict(**scope,detector=det,q=q,label=lab,median=float(np.median(a)),p25=float(np.quantile(a,.25)),p75=float(np.quantile(a,.75))))
            # Score matching, independent of every JPEG response.
            pp,pc=match(y,z[:,0],gen,CONFIG['matched_caliper_sigma']*payload['zx_std'])
            for r in pc:matchcov.append(dict(**scope,detector=det,**r))
            sig=np.column_stack([z[:,1]-z[:,0],z[:,5]-z[:,0],shape(z)[:,1],shape(z)[:,3],fx['LR_affine_residual'][:,4]])*payload['directions'][None,:]
            names=['oriented_delta95','oriented_delta40','oriented_tail_drift','oriented_bend','oriented_affine_residual40']
            parent={c:c for c in comp}
            def find(c):
                while parent[c]!=c:parent[c]=parent[parent[c]];c=parent[c]
                return c
            for g,ri,fi,dist in pp:
                a,b=find(comp[ri]),find(comp[fi]);parent[max(a,b)]=min(a,b)
                matchpairs.append(dict(**scope,detector=det,generator=g,real_id=rs[ri]['id'],fake_id=rs[fi]['id'],real_zx=float(z[ri,0]),fake_zx=float(z[fi,0]),standardized_distance=dist/payload['zx_std']))
            if pp:
                clusters=np.array([find(comp[ri]) for _,ri,_,_ in pp]);cu=np.unique(clusters);cc=np.searchsorted(cu,clusters);mrg=np.random.default_rng(CONFIG['seed']);mw=mrg.multinomial(len(cu),np.full(len(cu),1/len(cu)),size=CONFIG['bootstrap']).astype(np.uint16)[:,cc]
                gs=np.array([p[0] for p in pp]);ri=np.array([p[1] for p in pp]);fi=np.array([p[2] for p in pp]);dist=np.array([p[3]/payload['zx_std'] for p in pp]);dd=sig[fi]-sig[ri]
                for g in ['ALL',*gens]:
                    ix=np.arange(len(pp)) if g=='ALL' else np.flatnonzero(gs==g)
                    basegap=z[fi,0]-z[ri,0]
                    for j,name in enumerate(names):
                        if len(ix)<CONFIG['matched_min_pairs']:continue
                        wins=(dd[ix,j]>0).astype(float)+.5*(dd[ix,j]==0);ww=mw[:,ix].astype(float)
                        with np.errstate(divide='ignore',invalid='ignore'):boot=(ww*wins[None,:]).sum(1)/ww.sum(1)
                        bwins=(basegap[ix]>0).astype(float)+.5*(basegap[ix]==0)
                        with np.errstate(divide='ignore',invalid='ignore'):gainboot=(ww*(wins-bwins)[None,:]).sum(1)/ww.sum(1)
                        lo,hi=interval(boot);gl,gh=interval(gainboot);matched.append(dict(**scope,detector=det,generator=g,signal=name,pairs=len(ix),matched_graph_components=len(set(clusters[ix])),paired_ordering_rate=float(wins.mean()),low=lo,high=hi,zx_paired_ordering_rate=float(bwins.mean()),ordering_gain_vs_zx=float((wins-bwins).mean()),gain_low=gl,gain_high=gh,mean_oriented_fake_minus_real=float(dd[ix,j].mean()),median_oriented_fake_minus_real=float(np.median(dd[ix,j])),mean_zx_gap_sigma=float(dist[ix].mean()),max_zx_gap_sigma=float(dist[ix].max()),interpretation='paired ordering rate, not ordinary ROC AUC; >=20 pairs only; matched-pair connected content components bootstrap; zx ordering reports remaining imperfect matching'))
            # Fixed score bins plus observed encoding/resolution/texture common support.
            for mode in ['zx20','zx20_encoding_resolution_texture']:
                cells=defaultdict(list)
                for i,r in enumerate(rs):
                    m=devimg.get(r['id'],r);key=(gen[i],int(np.searchsorted(payload['zx_quantiles'][1:-1],z[i,0])))
                    if mode!='zx20':
                        fmt=m.get('source_format') or m.get('format') or m.get('analysis_file_format','unknown');quant=m.get('source_quantization',m.get('jpeg_quantization_sha256','unknown'));sampling=str(m.get('source_sampling',m.get('jpeg_sampling','unknown')))
                        if cond=='common_J90':fmt,quant,sampling='JPEG','common_added_Q90','2'
                        area=int(m['width'])*int(m['height']);res=int(np.searchsorted([256**2,512**2,1024**2],area,side='right'));tex=int(np.searchsorted(texture_edges,float(m['texture'])))
                        key=key+(fmt,quant,sampling,res,tex)
                    cells[key].append(i)
                cells=[np.array(v) for v in cells.values() if min(np.bincount(y[v],minlength=2))>=10]
                for name,s in scores.items():
                    if name=='native_full':continue
                    for g in gens:
                        chosen=[ix for ix in cells if gen[ix[0]]==g]
                        if not chosen:continue
                        ix=np.concatenate(chosen);ww=np.array([min(np.bincount(y[v],minlength=2)) for v in chosen]);auc=float(np.average([roc_auc_score(y[v],s[v]) for v in chosen],weights=ww))
                        controlled.append(dict(**scope,detector=det,control=mode,generator=g,method=name,within_stratum_AUC=auc,cells=len(chosen),covered_real=int((y[ix]==0).sum()),covered_fake=int((y[ix]==1).sum()),**{'covered_'+k:v for k,v in metric(y[ix],s[ix],payload['thresholds'][name]).items()}))
            # Cross-test-disjoint subset is diagnostic and may lack one class.
            if dataset=='GenImage':
                ix=np.flatnonzero([not r.get('A01_overlap') for r in rs])
                for name,s in scores.items():
                    metrics.append(dict(**scope,detector=det,method=name,operating_point='dev_fpr5',generator='A01_DISJOINT',threshold=payload['thresholds'][name],threshold_source=payload['threshold_sources'][name],**metric(y[ix],s[ix],payload['thresholds'][name])))
            plotdata[dataset,cond,det]=(z,y,payload)
            writecsv(ROOT/'operating_metrics.csv',metrics);writecsv(ROOT/'paired_differences.csv',diffs);writecsv(ROOT/'error_corrections.csv',flip)
    writecsv(ROOT/'shrinkage_external.csv',shrinks);writecsv(ROOT/'matched_response.csv',matched);writecsv(ROOT/'matched_coverage.csv',matchcov);writecsv(ROOT/'matched_pairs.csv',matchpairs);writecsv(ROOT/'controlled_response.csv',controlled);writecsv(ROOT/'trajectory_distributions.csv',curves);writecsv(ROOT/'coverage.csv',coverage)
    exclusions=[dict(id=r['id'],dataset='GenImage',reason='nonfinite/missing at least one detector or condition') for i,r in enumerate(allrows) if not gvalid[i]];writecsv(ROOT/'processing_exclusions.csv',exclusions,['id','dataset','reason'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=ROOT/'plots';plots.mkdir(exist_ok=True)
    fig,axs=plt.subplots(3,3,figsize=(13,10),constrained_layout=True)
    for row,(ds,co,_,_,_) in enumerate(datasets):
        for col,de in enumerate(DETS):
            z,y,p=plotdata[ds,co,de];ax=axs[row,col]
            for lab,color,name in [(0,'#2864a4','Real'),(1,'#ca5a36','Fake')]:
                ii=np.flatnonzero(y==lab);ii=ii[::max(1,len(ii)//700)];ax.scatter(z[ii,0],z[ii,5]-z[ii,0],s=7,alpha=.25,c=color,label=name)
            xs=np.quantile(z[:,0],[.01,.99]);ax.plot(xs,(p['affine'][0,4]-1)*xs+p['affine'][1,4],'k--',lw=1,label='Dev affine prediction');ax.set(title=f'{de.upper()} | {ds} {co}',xlabel='Original fake logit',ylabel='Delta logit Q40');ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8);fig.savefig(plots/'zx_vs_delta40.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,de in zip(axs,DETS):
        for lab,colr,name in [(0,'#2864a4','Real'),(1,'#ca5a36','Fake')]:
            rs=[r for r in curves if r['dataset']=='AIGCDetectBenchmark' and r['detector']==de and r['label']==lab];a=np.array([[r['median'],r['p25'],r['p75']] for r in rs]);ax.plot(QS[1:],a[:,0],marker='o',c=colr,label=name);ax.fill_between(QS[1:],a[:,1],a[:,2],color=colr,alpha=.15)
        ax.invert_xaxis();ax.set(title=de.upper(),xlabel='JPEG quality (independent)',ylabel='Delta logit');ax.grid(alpha=.2)
    axs[0].legend();fig.suptitle('Known AIGCDetectBenchmark sample: median / image IQR');fig.savefig(plots/'trajectory_three_detectors.png',dpi=160);plt.close(fig)
    # Summary stays literal; narrative review is written after inspecting all results.
    mainrows=[r for r in metrics if r['method'] in ['native_aligned','native_full','LR_zx','LR_zx_shape'] and r['operating_point']=='dev_fpr5' and r['generator'] in ['ALL','MACRO']]
    writecsv(ROOT/'main_metrics.csv',mainrows)
    mainerr=[r for r in flip if r['method']=='LR_zx_shape' and r['baseline']=='native_aligned' and r['operating_point']=='dev_fpr5' and r['generator']=='ALL'];writecsv(ROOT/'main_error_corrections.csv',mainerr)
    lines=['# J02 server experiment results','Exploratory mechanistic validation; all computation on existing server.','0 real / 1 fake; higher score=fake; strict score>threshold. Native full uses R05 held-out calibration source as labelled, all other main comparisons use J02 held-out calibration Real.','## Main metrics','|Dataset|Condition|Detector|Method|Group|AUC|ACC|BACC|TNR|TPR|FPR|TN|FP|FN|TP|','|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in mainrows:
        lines.append('|'+ '|'.join(str(r[k]) if k not in MS else f"{r[k]:.6f}" for k in ['dataset','condition','detector','method','generator','AUC','ACC','BACC','TNR','TPR','FPR'])+'|'+ '|'.join(str(r.get(k,'')) for k in ['TN','FP','FN','TP'])+'|')
    lines+=['## Limits','Old DDA pool used only for linear probe mechanistic diagnosis; no new A/B training or detector fine-tuning. Both A01 and the method motivation have been seen. GenImage audit is sample-level, not full dataset independence certification. Shared test components, unknown prior encoding and small calibration uncertainty remain. All quality/feature/model choices were fixed before this run; no result-based selection. Common_J90 controls added encoding only.','## Files','operating_metrics.csv: all metrics per generator, ALL, MACRO, worst and disjoint scopes; paired_differences.csv: paired bootstrap intervals; error_corrections.csv: corrected and newly introduced errors; matched_response.csv: score-conditioned paired ordering; controlled_response.csv: within-observable-stratum results; shrinkage_external.csv: frozen affine goodness of fit.']
    (ROOT/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    dump(ROOT/'analysis_complete.json',dict(status='COMPLETE',seconds=time.time()-start,datasets=2,conditions=3,detectors=DETS,A01_N=len(ai),GenImage_N=len(gi),GenImage_excluded=len(allrows)-len(gi),bootstrap=CONFIG['bootstrap'],test_tuning=False))
    print('ANALYSIS_COMPLETE',round(time.time()-start,1),flush=True)

if __name__=='__main__':main()
