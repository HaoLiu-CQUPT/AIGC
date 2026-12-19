"""Apply every frozen DEV model to A01 features; no fit or test calibration."""
from r04_metrics import *
import sys,time
import torch,joblib
from torch.func import stack_module_state,functional_call,vmap
from r04_model import ResponseModel

def main():
    det=sys.argv[1];device='cuda:'+sys.argv[2];started=time.time();check_lock();torch.set_num_threads(1)
    for name,expected in json.loads((ROOT/'evaluation_code_lock.json').read_text())['code_sha256'].items():assert sha(ROOT/name)==expected,name
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/'external';out.mkdir(exist_ok=True);d=DETECTORS[det]
    feature=A01/'features'/det;ex=json.loads((feature/'summary.json').read_text())
    assert ex['status']=='COMPLETE'
    # Verify cached tensor arrays themselves, beyond directory and summary existence.
    dependencies=[]
    for name,key in [('features.npy','feature_array_sha256'),('raw_logits.npy','raw_array_sha256'),('contract.json','contract_sha256')]:
        actual=sha(feature/name);assert actual==ex[key];dependencies.append({'path':str(feature/name),'sha256':actual})
    h=np.load(feature/'features.npy',mmap_mode='r');raw=np.load(feature/'raw_logits.npy',mmap_mode='r')
    valid=np.load(feature/'main_valid.npy')
    for other in DETECTORS:assert np.array_equal(valid,np.load(A01/'features'/other/'main_valid.npy'))
    assert len(valid)==152598 and valid.sum()==152581
    rows=[json.loads(line) for line in (A01/'data_manifest.jsonl').open()]
    ids=np.array([r['id'] for r in rows]);y=np.array([r['label'] for r in rows],int);gen=np.array([r['generator'] for r in rows]);generators=sorted(set(gen))
    conditions=[];validation=[]
    n=len(valid);score=np.lib.format.open_memmap(out/f'{det}_scores.npy',mode='w+',dtype='float64',shape=(n,len(VARIANTS)*15));score[:]=np.nan
    for vi,variant in enumerate(VARIANTS):
        nets=[];scalers=[];catalog=[]
        for seed in CONFIG['seeds']:
            for of in range(5):
                folder=ROOT/'tasks'/det/f'{variant}_seed{seed}_outer{of}';meta=json.loads((folder/'result.json').read_text())
                checkpoint=torch.load(folder/'outer_model.pt',map_location='cpu',weights_only=False)
                net=ResponseModel(d,variant);net.load_state_dict(checkpoint['state_dict']);net.eval().to(device)
                for p in net.parameters():p.requires_grad_(False)
                nets.append(net);scalers.append(joblib.load(folder/'outer_model.scaler.joblib'))
                catalog.append({'detector':det,'variant':variant,'seed':seed,'outer_fold':of,'threshold':meta['threshold'],'model':str(folder/'outer_model.pt'),'model_sha256':sha(folder/'outer_model.pt'),'scaler_sha256':sha(folder/'outer_model.scaler.joblib')})
        params,buffers=stack_module_state(nets);template=nets[0]
        def forward(p,b,x):return functional_call(template,(p,b),(x,))[0]
        batched=vmap(forward,in_dims=(0,0,0))
        mean=torch.tensor(np.stack([sc.mean_ for sc in scalers]),device=device,dtype=torch.float64)[:,None,None,:]
        scale=torch.tensor(np.stack([sc.scale_ for sc in scalers]),device=device,dtype=torch.float64)[:,None,None,:]
        thresholds=np.array([r['threshold'] for r in catalog])
        corrections=0
        for start in range(0,n,1024):
            end=min(start+1024,n);ix=np.arange(start,end)[valid[start:end]]
            if not len(ix):continue
            HH=selected(np.asarray(h[ix,:3,:],dtype=np.float32),variant)
            with torch.inference_mode():
                base=torch.from_numpy(HH.copy()).to(device).double()[None,:,:,:]
                xx=((base-mean).float().double()/scale).float()
                ss=batched(params,buffers,xx).cpu().numpy().astype(float).T
            assert np.isfinite(ss).all()
            # Resolve numerical boundary cases on CPU using the original sklearn scaler.
            for k in range(15):
                near=(np.abs(ss[:,k]-thresholds[k])<.002)|(np.abs(ss[:,k])<.002)
                if near.any():
                    cpu=ResponseModel(d,variant);cpu.load_state_dict({key:value.detach().cpu() for key,value in nets[k].state_dict().items()});cpu.eval()
                    # Preserve the full original shard batch: BLAS rounding can change
                    # exact threshold ties when only the near-threshold rows are run.
                    inp=torch.from_numpy(scalers[k].transform(HH.reshape(-1,d)).reshape(HH.shape).astype(np.float32))
                    with torch.inference_mode():vv,_=cpu(inp)
                    ss[near,k]=vv.numpy()[near];corrections+=int(near.sum())
            score[ix,vi*15:(vi+1)*15]=ss
        score.flush()
        # Independent CPU replay: fixed rows and closest threshold cases for every model.
        for k,rec in enumerate(catalog):
            s=np.asarray(score[:,vi*15+k]);good=np.flatnonzero(valid)
            nearest=good[np.argsort(np.abs(s[good]-thresholds[k]))[:2]]
            chosen=np.unique(np.r_[good[:8],good[-8:],nearest])
            cpu=ResponseModel(d,variant)
            cpu.load_state_dict({key:value.detach().cpu() for key,value in nets[k].state_dict().items()});cpu.eval()
            cs=np.empty(len(chosen))
            for shard in np.unique(chosen//1024):
                lo=int(shard)*1024;hi=min(lo+1024,n);ii=np.arange(lo,hi)[valid[lo:hi]]
                HH=selected(np.asarray(h[ii,:3,:],dtype=np.float32),variant)
                inp=torch.from_numpy(scalers[k].transform(HH.reshape(-1,d)).reshape(HH.shape).astype(np.float32))
                with torch.inference_mode():vv,_=cpu(inp)
                take=(chosen>=lo)&(chosen<hi);cs[take]=vv.numpy()[np.searchsorted(ii,chosen[take])]
            difference=float(np.max(np.abs(cs-s[chosen])))
            assert np.allclose(cs,s[chosen],atol=1e-4,rtol=1e-5),(det,variant,k,difference)
            assert np.array_equal(cs>thresholds[k],s[chosen]>thresholds[k])
            validation.append({**rec,'replay_rows':len(chosen),'CPU_GPU_max_abs_score_difference':difference,'predictions_equal':True,'boundary_rows_recomputed_CPU_for_variant':corrections})
        conditions.extend(catalog)
        print('EXTERNAL_VARIANT_COMPLETE',det,variant,round(time.time()-started,1),flush=True)
    # Compare the re-run original framework against the archived external predictions.
    prior_conditions=json.loads((A01/'predictions'/det/'conditions.json').read_text())
    prior=np.load(A01/'predictions'/det/'scores.npy',mmap_mode='r');baseline_checks=[]
    for j,c in enumerate(conditions):
        if c['variant']!=BASELINE:continue
        k=next(i for i,p in enumerate(prior_conditions) if p['method']=='S_R' and p['seed']==c['seed'] and p['outer_fold']==c['outer_fold'])
        ss=np.asarray(score[valid,j]);old=np.asarray(prior[valid,k]);diff=float(np.max(np.abs(ss-old)))
        assert np.allclose(ss,old,atol=1e-4,rtol=1e-5),(det,j,diff)
        mismatch=int(np.sum((ss>c['threshold'])!=(old>c['threshold'])))
        assert mismatch==0
        baseline_checks.append({'seed':c['seed'],'outer_fold':c['outer_fold'],'max_abs_score_difference':diff,'prediction_mismatches':mismatch})
    dump(out/f'{det}_conditions.json',conditions);pd.DataFrame(validation).to_csv(out/f'{det}_reload_validation.csv',index=False)
    metricrows=[]
    for j,c in enumerate(conditions):
        for op,th in [('dev_fpr5',c['threshold']),('default_0',0.)]:
            for group in ['ALL',*generators]:
                mask=valid if group=='ALL' else valid&(gen==group)
                ss=np.asarray(score[mask,j]);mm=metrics(y[mask],ss,ss>th)
                metricrows.append({k:c[k] for k in ['detector','variant','seed','outer_fold']}|{'operating_point':op,'group':group,**mm})
    # Native raw-head comparator at default threshold and DEV-only calibrated thresholds.
    for op in ['dev_fpr5','default_0']:
        catalog=pd.read_csv(A01/'prior_b0_threshold_catalog.csv')
        native=[(int(r.outer_fold),float(r.threshold)) for r in catalog[catalog.detector==det].itertuples()] if op=='dev_fpr5' else [(-1,0.)]
        for of,th in native:
            for group in ['ALL',*generators]:
                mask=valid if group=='ALL' else valid&(gen==group);ss=np.asarray(raw[mask,0])
                metricrows.append({'detector':det,'variant':'B0_raw_aligned','seed':0,'outer_fold':of,'operating_point':op,'group':group,**metrics(y[mask],ss,ss>th)})
    for k,c in enumerate(prior_conditions):
        if c['method']!='Hx_LR':continue
        for op,th in [('dev_fpr5',float(c['threshold'])),('default_0',0.)]:
            for group in ['ALL',*generators]:
                mask=valid if group=='ALL' else valid&(gen==group);ss=np.asarray(prior[mask,k])
                metricrows.append({'detector':det,'variant':'Hx_LR','seed':c['seed'],'outer_fold':c['outer_fold'],'operating_point':op,'group':group,**metrics(y[mask],ss,ss>th)})
    pd.DataFrame(metricrows).to_csv(out/f'{det}_model_metrics.csv',index=False)
    # Per-generator valid coverage and confusion counts remain available, including failures.
    pd.DataFrame([{'generator':g,'source_N':int((gen==g).sum()),'valid_N':int((valid&(gen==g)).sum()),'excluded_N':int((~valid&(gen==g)).sum())} for g in generators]).to_csv(out/f'{det}_coverage.csv',index=False)
    dump(out/f'{det}_summary.json',{'status':'COMPLETE','N':n,'valid_N':int(valid.sum()),'excluded_N':int((~valid).sum()),'models':len(conditions),'seconds':time.time()-started,'device':device,'training_calls':0,'scaler_fit_calls':0,'threshold_tuning_calls':0,'baseline_replay':baseline_checks,'dependencies':dependencies,'scores_sha256':sha(out/f'{det}_scores.npy'),'inference':'GPU float32 TF32 off; sklearn standardization rounding reproduced; threshold-near .002 logits replayed on CPU; CPU sample tolerance atol1e-4 rtol1e-5'})
    print('EXTERNAL_COMPLETE',det,time.time()-started,flush=True)

if __name__=='__main__':main()
