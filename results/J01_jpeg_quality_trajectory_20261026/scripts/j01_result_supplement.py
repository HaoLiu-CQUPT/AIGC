"""Post-run interpretation checks on frozen outputs; no inference or threshold retuning."""
from j01_common import *
import numpy as np
from sklearn.metrics import roc_auc_score
from j01_analyze import weighted_auc,interval,measure,threshold

def main():
    check_lock();out=ROOT/'interpretation_supplement';out.mkdir(exist_ok=True)
    assert not (out/'completion.json').exists(),'supplement already complete'
    dump(out/'analysis_plan.json',dict(date='2026-10-26',timing='post-run interpretation after observing original J01 tables',tasks=['paired AUC of frozen response vs original score at every Q','image RMSE diagnostic and quantization/format/resolution/texture common support'],no_new_forward=True,no_training=True,no_test_direction_or_threshold_selection=True,original_results_unchanged=True,source_protocol_lock_sha256=sha(ROOT/'protocol_lock.json')))
    rows=records();valid=np.load(ROOT/'common_valid.npy');sp=np.array([r['split'] for r in rows]);gen=np.array([r['generator'] for r in rows]);yy=np.array([r['label'] for r in rows]);comp=np.array([r['component_id'] for r in rows])
    ext=np.flatnonzero(valid&(sp=='external'));dev=np.flatnonzero(valid&(sp=='development'));y=yy[ext];gs=sorted(set(gen[ext]));dg=sorted(set(gen[dev][yy[dev]==1]))
    co=np.load(ROOT/'bootstrap_component_order.npy');cw=np.load(ROOT/'bootstrap_component_weights.npy',mmap_mode='r');weights=cw[:,np.searchsorted(co,comp[ext])]
    cal={(r['detector'],int(r['q'])):r for r in readcsv(ROOT/'calibration.csv')}
    paired=[]
    for det in DETS:
        z=np.load(ROOT/'features'/det/'logits.npy',mmap_mode='r');baseline=np.asarray(z[ext,0],dtype=np.float64);cache={}
        for g in ['ALL']+gs:
            j=np.arange(len(ext)) if g=='ALL' else np.flatnonzero(gen[ext]==g);reps=[]
            for off in range(0,2000,64):reps.extend(weighted_auc(y[j],baseline[j],weights[off:off+64,j]))
            cache[g]=(j,np.array(reps),roc_auc_score(y[j],baseline[j]))
        for qj,q in enumerate(QUALITIES):
            if q==0:continue
            s=int(cal[(det,q)]['direction'])*(np.asarray(z[ext,qj],dtype=np.float64)-baseline);mr=[];ma=[];mb=[]
            for g in ['ALL']+gs:
                j,br,ba=cache[g];sr=[]
                for off in range(0,2000,64):sr.extend(weighted_auc(y[j],s[j],weights[off:off+64,j]))
                sa=roc_auc_score(y[j],s[j]);diff=np.array(sr)-br
                paired.append(dict(detector=det,q=q,generator=g,original_AUC=ba,response_AUC=sa,response_minus_original_AUC=sa-ba,**interval(diff)))
                if g!='ALL':mr.append(diff);ma.append(sa);mb.append(ba)
            paired.append(dict(detector=det,q=q,generator='MACRO',original_AUC=float(np.mean(mb)),response_AUC=float(np.mean(ma)),response_minus_original_AUC=float(np.mean(ma)-np.mean(mb)),**interval(np.mean(mr,axis=0))))
        print('PAIRED_DONE',det,flush=True)
    writecsv(out/'paired_response_vs_original_AUC.csv',paired)
    im={(r['id'],int(r['q'])):r for r in readcsv(ROOT/'image_manifest.csv')}
    edges=np.array(json.loads((ROOT/'texture_bins.json').read_text())['edges']);cells={}
    for j,i in enumerate(ext):
        m=im[(rows[i]['id'],0)];area=int(m['width'])*int(m['height']);rb=0 if area<256**2 else 1 if area<512**2 else 2 if area<1024**2 else 3
        key=(gen[i],m['source_format'],rb,int(np.searchsorted(edges,float(m['texture']))),m['source_quantization'],m['source_sampling'])
        cells.setdefault(key,[]).append(j)
    cells=[(k,np.array(j)) for k,j in cells.items() if min(np.bincount(y[j],minlength=2))>=20]
    metrics=[];calib=[];dist=[];control=[]
    for q in QUALITIES[1:]:
        raw=np.array([float(im[(r['id'],q)]['rmse']) for r in rows])
        da=np.mean([roc_auc_score(yy[dev[(yy[dev]==0)|(gen[dev]==g)]],raw[dev[(yy[dev]==0)|(gen[dev]==g)]]) for g in dg]);direction=1 if da>=.5 else -1
        s=direction*raw;t=threshold(s[dev[yy[dev]==0]])
        calib.append(dict(signal='image_RMSE',q=q,direction=direction,threshold=t,source='development Real only; direction from development three-generator macro AUC',development_AUC_before_direction=float(da),external_labels_used=False))
        group_metrics=[];macrorep=[];ss=s[ext]
        for g in ['ALL']+gs:
            j=np.arange(len(ext)) if g=='ALL' else np.flatnonzero(gen[ext]==g);ix=ext[j];m=measure(y[j],ss[j],t);rep=[]
            for off in range(0,2000,64):rep.extend(weighted_auc(y[j],ss[j],weights[off:off+64,j]))
            entry=dict(signal='image_RMSE',q=q,generator=g,direction=direction,threshold=t,**m,**{'AUC_'+k:v for k,v in interval(rep).items()});metrics.append(entry)
            if g!='ALL':group_metrics.append(entry);macrorep.append(rep)
            for label in [0,1]:
                a=raw[ix[yy[ix]==label]];dist.append(dict(signal='image_RMSE',q=q,generator=g,label=label,N=len(a),mean=float(a.mean()),median=float(np.median(a)),p25=float(np.quantile(a,.25)),p75=float(np.quantile(a,.75))))
        metrics.append(dict(signal='image_RMSE',q=q,generator='MACRO',direction=direction,threshold=t,**{k:float(np.mean([r[k] for r in group_metrics])) for k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']},**{'AUC_'+k:v for k,v in interval(np.mean(macrorep,axis=0)).items()}))
        grouped={}
        for key,j in cells:
            nr,nf=np.bincount(y[j],minlength=2);rep=[]
            for off in range(0,2000,64):rep.extend(weighted_auc(y[j],ss[j],weights[off:off+64,j]))
            grouped.setdefault(key[0],[]).append((roc_auc_score(y[j],ss[j]),min(nr,nf),np.array(rep),set(j.tolist())))
        reps=[];points=[];counts=[0,0]
        for g,items in grouped.items():
            mass=np.array([r[1] for r in items]);a=float(np.average([r[0] for r in items],weights=mass));rr=np.average([r[2] for r in items],axis=0,weights=mass);j=np.array(sorted(set.union(*[r[3] for r in items])))
            nr,nf=np.bincount(y[j],minlength=2);control.append(dict(signal='image_RMSE',q=q,generator=g,AUC=a,**interval(rr),covered_real=int(nr),covered_fake=int(nf),covered_generators=1));reps.append(rr);points.append(a);counts[0]+=int(nr);counts[1]+=int(nf)
        if points:control.append(dict(signal='image_RMSE',q=q,generator='MACRO',AUC=float(np.mean(points)),**interval(np.mean(reps,axis=0)),covered_real=counts[0],covered_fake=counts[1],covered_generators=len(points)))
    writecsv(out/'image_RMSE_operating_metrics.csv',metrics);writecsv(out/'image_RMSE_calibration.csv',calib);writecsv(out/'image_RMSE_distribution.csv',dist);writecsv(out/'image_RMSE_common_support.csv',control)
    payload=[dict(path=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.glob('*')) if p.is_file()]
    writecsv(out/'artifact_sha256.csv',payload);dump(out/'completion.json',dict(status='COMPLETE',post_run_exploratory=True,new_forward_calls=0,new_training_calls=0,original_results_unchanged=True))
    print('SUPPLEMENT_COMPLETE',flush=True)
if __name__=='__main__':main()
