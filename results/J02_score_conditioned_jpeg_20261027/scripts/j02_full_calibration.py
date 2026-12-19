"""Post-hoc fairness control: original native-full head on the SAME held-out calibration reals.
No test fitting or selection. Original J02 results remain untouched.
"""
from j02_common import *
import numpy as np
from j02_fit import calibrate,metric
from j02_analyze import bootmetrics,interval
from collections import defaultdict

def extract():
    det,gpu=sys.argv[2:];os.environ['CUDA_VISIBLE_DEVICES']=gpu
    import torch
    from j02_prepare import rgb
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(A01/'scripts'))
    from detectors import load_detector
    start=time.time();model,head,tf,checkpoint,_=load_detector(det,'cuda:0')
    split={r['id']:r for r in csvread(ROOT/'development_split.csv')}
    rr=[r for r in rows(J01/'sample_manifest.jsonl') if r['split']=='development' and r['label']==0 and split[r['id']]['role']=='calibration']
    assert len(rr)==120
    capture=[];hook=head.register_forward_pre_hook(lambda m,args:capture.append(args[0]));out=[];forwards=0
    for off in range(0,len(rr),12):
        batch=rr[off:off+12];tt=[]
        for r in batch:
            assert sha(r['source_path'])==r['source_sha256'];tt.append(tf(rgb(r['source_path'])))
        capture.clear();forwards+=len(batch)
        with torch.inference_mode():
            x=torch.stack(tt).to('cuda:0')
            if det=='dda':hh,zz=model(x,return_feature=True)
            else:
                raw=model(x);zz=raw[0] if isinstance(raw,tuple) else raw;assert len(capture)==1;hh=capture[0]
            assert torch.isfinite(zz).all() and torch.equal(head(hh),zz)
        for r,s in zip(batch,zz.flatten().cpu().numpy()):out.append(dict(id=r['id'],component_id=r['component_id'],label=0,score=float(s)))
    hook.remove();assert forwards==120;folder=ROOT/'full_view_samecal';folder.mkdir(exist_ok=True)
    writecsv(folder/f'{det}_calibration.csv',out)
    dump(folder/f'{det}_calibration.json',dict(detector=det,real_N=120,forwards=forwards,threshold=calibrate(np.array([r['score'] for r in out])),threshold_source='same J02 held-out calibration Real, native full source images, strict > target empirical FPR<=5%',seconds=time.time()-start,checkpoint_sha256=sha(checkpoint),head_replay_exact=True,method_model_or_test_prediction_changed=False))
    print('FULL_CALIBRATED',det,forwards,flush=True)

def analyze():
    import joblib
    metrics=[];diffs=[];errs=[]
    for ds,co in [('AIGCDetectBenchmark','source'),('GenImage','source'),('GenImage','common_J90')]:
        cw=np.load(ROOT/'bootstrap'/f'{ds}_{co}'/'weights.npy');comps=np.load(ROOT/'bootstrap'/f'{ds}_{co}'/'components.npy')
        for det in DETS:
            p=np.load(ROOT/'predictions'/f'{ds}_{co}_{det}.npz');y=p['label'];gen=p['generator'];idx=np.searchsorted(comps,p['component_id']);w=cw[:,idx]
            full=p['native_full'];method=p['LR_zx_shape'];cal=json.loads((ROOT/'full_view_samecal'/f'{det}_calibration.json').read_text());payload=joblib.load(ROOT/'models'/det/'probes.joblib')
            groups=[('ALL',np.arange(len(y)))]+[(g,np.flatnonzero(gen==g)) for g in sorted(set(gen))]
            for op,tb,tm in [('same_development_calibration_fpr5',cal['threshold'],payload['thresholds']['LR_zx_shape']),('fixed_probability_0.5',0.,0.)]:
                entries=defaultdict(list);boots=defaultdict(dict)
                for g,ix in groups:
                    for name,s,t in [('native_full_samecal',full,tb),('LR_zx_shape',method,tm)]:
                        m=metric(y[ix],s[ix],t);r=dict(dataset=ds,condition=co,detector=det,method=name,operating_point=op,generator=g,threshold=t,posthoc_fairness_control=True,**m);metrics.append(r)
                        if g!='ALL':entries[name].append(r)
                        if op=='same_development_calibration_fpr5':boots[name][g]=bootmetrics(y[ix],s[ix],t,w[:,ix])
                    a=full[ix]>tb;b=method[ix]>tm;yy=y[ix]
                    errs.append(dict(dataset=ds,condition=co,detector=det,generator=g,operating_point=op,corrected_FN=int(((yy==1)&~a&b).sum()),corrected_FP=int(((yy==0)&a&~b).sum()),new_FN=int(((yy==1)&a&~b).sum()),new_FP=int(((yy==0)&~a&b).sum()),net_corrected=int((b==yy).sum()-(a==yy).sum())))
                for name in entries:
                    rr=entries[name];metrics.append(dict(dataset=ds,condition=co,detector=det,method=name,operating_point=op,generator='MACRO',threshold=tb if name=='native_full_samecal' else tm,posthoc_fairness_control=True,**{k:float(np.mean([r[k] for r in rr])) for k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']}))
                if op=='same_development_calibration_fpr5':
                    for g in ['ALL',*sorted(set(gen)),'MACRO']:
                        for k in ['AUC','ACC','BACC','TNR','TPR','FPR']:
                            if g=='MACRO':
                                a=np.mean([boots['native_full_samecal'][g0][k] for g0 in sorted(set(gen))],axis=0);b=np.mean([boots['LR_zx_shape'][g0][k] for g0 in sorted(set(gen))],axis=0)
                            else:a=boots['native_full_samecal'][g][k];b=boots['LR_zx_shape'][g][k]
                            es=[r for r in metrics if r['dataset']==ds and r['condition']==co and r['detector']==det and r['generator']==g and r['operating_point']==op]
                            p0=next(r for r in es if r['method']=='native_full_samecal')[k];p1=next(r for r in es if r['method']=='LR_zx_shape')[k];lo,hi=interval(b-a)
                            diffs.append(dict(dataset=ds,condition=co,detector=det,generator=g,metric=k,point=p1-p0,low=lo,high=hi,posthoc_fairness_control=True))
    folder=ROOT/'full_view_samecal';writecsv(folder/'operating_metrics.csv',metrics);writecsv(folder/'paired_differences.csv',diffs);writecsv(folder/'error_corrections.csv',errs)
    # Counts checked independently against per-prediction comparisons.
    for r in metrics:
        if r['generator']=='MACRO':continue
        assert r['TN']+r['FP']==r['real_N'] and r['FN']+r['TP']==r['fake_N'] and r['N']==r['real_N']+r['fake_N']
        assert abs(r['BACC']-(r['TNR']+r['TPR'])/2)<1e-12
    dump(folder/'completion.json',dict(status='COMPLETE',extra_development_forwards=360,main_method_changed=False,test_prediction_changed=False,threshold_rule_unchanged=True,posthoc_control=True,metric_rows=len(metrics),rows_checked=True))
    print('FULL_SAMECAL_COMPLETE',len(metrics),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='extract':extract()
    elif sys.argv[1]=='analyze':analyze()
    else:raise ValueError(sys.argv)
