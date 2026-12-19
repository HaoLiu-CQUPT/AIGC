from r07_common import *
from r07_model import Model
from r07_legacy import ResponseModel
from r07_metrics import metrics,MEASURES
import numpy as np,pandas as pd,torch,joblib
COUNTS=['N','real_n','fake_n','TN','FP','FN','TP']

def main():
    lock();det=sys.argv[1];torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rr=rows(ROOT/'data_manifest.jsonl');meta=json.loads((ROOT/'sample_lock.json').read_text());assert sha(ROOT/'data_manifest.jsonl')==meta['manifest_sha256'];valid=np.load(ROOT/'common_valid.npy');good=np.flatnonzero(valid);y=np.array([r['label'] for r in rr]);gen=np.array([r['generator'] for r in rr]);generators=sorted(set(gen));d=CFG['detectors'][det]
    scopes={}
    for scope in CFG['evaluation_scopes']:
        p=ROOT/'scope_masks'/f'{scope}.npy';assert sha(p)==meta['scope_mask_sha256'][scope];scopes[scope]=np.load(p)&valid
    freeze=json.loads((ROOT/'model_freeze.json').read_text());assert sha(ROOT/'selected_checkpoint_catalog.json')==freeze['catalog_sha256'];catalog=[r for r in json.loads((ROOT/'selected_checkpoint_catalog.json').read_text()) if r['detector']==det]
    folder=ROOT/'features'/det;featuremeta=json.loads((folder/'completion.json').read_text());assert sha(folder/'features.npy')==featuremeta['features_sha256'] and sha(folder/'logits.npy')==featuremeta['logits_sha256'];h=np.load(folder/'features.npy',mmap_mode='r');raw=np.load(folder/'logits.npy',mmap_mode='r')
    out=ROOT/'external'/det;out.mkdir(parents=True,exist_ok=True);records=[];by={};conditions=[];start=time.time()
    def collect(method,seed,score,epoch=0):
        assert np.isfinite(score[valid]).all();dest=out/f'{method}_seed{seed}_scores.npy';np.save(dest,score)
        for scope,scopevalid in scopes.items():
            result=[]
            for group in ['ALL',*generators]:
                mask=scopevalid if group=='ALL' else scopevalid&(gen==group);m=metrics(y[mask],score[mask]);result.append(dict(scope=scope,detector=det,method=method,seed=seed,epoch=epoch,group=group,operating_point='fixed_probability_0.5',threshold_logit=0,**m))
            macro=dict(result[0],group='MACRO',generator_cells_with_both_classes=sum(r['real_n']>0 and r['fake_n']>0 for r in result[1:]))
            for k in MEASURES:
                a=np.array([r[k] for r in result[1:]],float);macro[k]=float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
            for k in COUNTS:macro[k]=None
            result.append(macro);records.extend(result);by[scope,method,seed]={r['group']:r for r in result}
        conditions.append(dict(method=method,seed=seed,epoch=epoch,score_path=dest.relative_to(ROOT).as_posix(),score_sha256=sha(dest)))
    collect('native_full',0,np.asarray(raw[:,14],float));collect('native_aligned',0,np.asarray(raw[:,0],float))
    for item in catalog:
        assert sha(item['checkpoint'])==item['model_sha256'] and sha(item['scaler'])==item['scaler_sha256'] and sha(item['training_result'])==item['training_result_sha256']
        saved=torch.load(item['checkpoint'],map_location='cpu');legacy=item['legacy_state_dict'];net=(ResponseModel(d,'pre_x_concat') if legacy else Model(d,item['variant'],CFG['qualities'])).to('cuda:0');net.load_state_dict(saved['state_dict']);net.eval();scaler=joblib.load(item['scaler']);ss=np.full(len(rr),np.nan,np.float32)
        def transform(ii):
            a=np.asarray(h[ii]);a=a[:,[0,1+CFG['qualities'].index(80),13]] if legacy else a
            return scaler.transform(a.reshape(-1,d)).reshape(-1,a.shape[1],d).astype('float32')
        with torch.inference_mode():
            for off in range(0,len(good),256):
                ii=good[off:off+256];ss[ii]=net(torch.from_numpy(transform(ii)).to('cuda:0'))[0].cpu().numpy()
            probe=good[:16];replay=net(torch.from_numpy(transform(probe)).to('cuda:0'))[0].cpu().numpy()
        assert np.allclose(replay,ss[probe],atol=2e-5,rtol=2e-5)
        collect(item['method'],item['seed'],ss,item['epoch']);conditions[-1]['model_sha256']=item['model_sha256'];conditions[-1]['reload_max_abs_difference']=float(np.max(np.abs(replay-ss[probe])))
        dump(out/'progress.json',dict(detector=det,models_done=len(conditions)-2,models_total=len(catalog),seconds=time.time()-start));print('GENIMAGE_EVALUATED',det,item['method'],item['seed'],flush=True);del net;torch.cuda.empty_cache()
    differences=[]
    for (scope,method,seed),current in by.items():
        if seed==0:continue
        for reference,rs in [('native_full',0),('R05_frozen_old_framework',seed),('single_j80',seed)]:
            for group,r in current.items():
                b=by[scope,reference,rs][group];differences.append(dict(scope=scope,detector=det,method=method,seed=seed,group=group,reference=reference,**{'delta_'+k:r[k]-b[k] if r[k] is not None else None for k in MEASURES+COUNTS}))
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False);pd.DataFrame(differences).to_csv(out/'paired_differences.csv',index=False);dump(out/'conditions.json',conditions)
    dump(out/'summary.json',dict(status='COMPLETE',detector=det,valid=int(valid.sum()),models=len(catalog),metrics_rows=len(records),metrics_sha256=sha(out/'metrics.csv'),differences_sha256=sha(out/'paired_differences.csv'),seconds=time.time()-start,test_selection=False,test_fitting=False,test_calibration=False))
if __name__=='__main__':main()
