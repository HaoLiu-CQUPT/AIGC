from r05_common import *
from r05_metrics import metrics
import numpy as np,pandas as pd,torch,joblib
from r05_model import ResponseModel
def main():
    check_lock();det=sys.argv[1];torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # All candidates must have completed development selection before any new test evaluation.
    for name in CONFIG['detectors']:assert json.loads((ROOT/f'training_summary_{name}.json').read_text())['status']=='COMPLETE'
    started=time.time();folder=A01/'features'/det;meta=json.loads((folder/'summary.json').read_text());assert meta['status']=='COMPLETE'
    for name,key in [('features.npy','feature_array_sha256'),('raw_logits.npy','raw_array_sha256'),('contract.json','contract_sha256')]:assert sha(folder/name)==meta[key],name
    h=np.load(folder/'features.npy',mmap_mode='r');raw=np.load(folder/'raw_logits.npy',mmap_mode='r');valid=np.load(folder/'main_valid.npy')
    for name in CONFIG['detectors']:assert np.array_equal(valid,np.load(A01/'features'/name/'main_valid.npy'))
    assert len(valid)==152598 and valid.sum()==152581
    rr=rows(A01/'data_manifest.jsonl');y=np.array([r['label'] for r in rr]);gen=np.array([r['generator'] for r in rr]);good=np.flatnonzero(valid);generators=sorted(set(gen));d=CONFIG['detectors'][det]
    out=ROOT/'external'/det;out.mkdir(parents=True,exist_ok=True);allmetrics=[];diagnostic=[];catalog=[];allscore=[]
    native=json.loads((ROOT/f'native_calibration_{det}.json').read_text())
    for c in native:
        s=np.asarray(raw[:,c['raw_slot']],float)
        for op,th in [('dev_fpr5',c['threshold']),('default_0',0.)]:
            for group in ['ALL',*generators]:
                ix=valid if group=='ALL' else valid&(gen==group)
                allmetrics.append(dict(detector=det,size='baseline',seed=0,method=c['method'],operating_point=op,group=group,threshold=th,**metrics(y[ix],s[ix],th)))
    trainrr=rows(ROOT/'data_manifest.jsonl');trainy=np.array([r['label'] for r in trainrr]);trainvalid=np.load(ROOT/'common_valid.npy');cal=trainvalid&np.array([r['role']=='calibration' for r in trainrr]);trainh=np.load(ROOT/'features'/det/'features.npy',mmap_mode='r')
    def score(net,scaler,array,indices):
        net.eval();result=np.full(len(array),np.nan)
        with torch.inference_mode():
            for off in range(0,len(indices),2048):
                ii=indices[off:off+2048];hh=np.asarray(array[ii,:3,:],np.float32);x=scaler.transform(hh.reshape(-1,d)).reshape(-1,3,d).astype(np.float32)
                result[ii]=net(torch.from_numpy(x).to('cuda:0'))[0].cpu().numpy().astype(float)
        return result
    for size in json.loads((ROOT/'training_subsets.json').read_text()):
        for seed in CONFIG['seeds']:
            task=ROOT/'tasks'/det/f'{size}_seed{seed}';r=json.loads((task/'result.json').read_text());assert r['status']=='COMPLETE' and sha(task/'best.pt')==r['model_sha256']
            scaler=joblib.load(task/'scaler.joblib');assert sha(task/'scaler.joblib')==r['scaler_sha256']
            checkpoints=[task/'best.pt',*sorted(task.glob('epoch_*.pt'),key=lambda p:int(p.stem.split('_')[1]))]
            for path in checkpoints:
                saved=torch.load(path,map_location='cpu');net=ResponseModel(d,CONFIG['architecture']).to('cuda:0');net.load_state_dict(saved['state_dict']);net.eval();ss=score(net,scaler,h,good)
                if path.name=='best.pt':
                    # CPU checkpoint/scaler replay on fixed rows checks deployment and numerical tolerance.
                    probe=good[:16];cpu=ResponseModel(d,CONFIG['architecture']);cpu.load_state_dict(saved['state_dict']);cpu.eval()
                    hh=np.asarray(h[probe,:3,:],np.float32);x=scaler.transform(hh.reshape(-1,d)).reshape(-1,3,d).astype(np.float32)
                    with torch.inference_mode():replay=cpu(torch.from_numpy(x))[0].numpy()
                    assert np.allclose(replay,ss[probe],atol=1e-4,rtol=1e-5),(det,size,seed,'CPU_GPU_replay')
                    threshold=r['threshold'];dest=allmetrics;condition=dict(detector=det,size=size,seed=seed,method='full_response',selected_epoch=r['selected_epoch'],model_sha256=sha(path),threshold=threshold,model=str(path));catalog.append(condition);allscore.append(ss)
                else:
                    from r05_metrics import threshold as calibrate
                    cc=score(net,scaler,trainh,np.flatnonzero(cal));threshold=calibrate(cc[cal&(trainy==0)]);dest=diagnostic
                for op,th in [('dev_fpr5',threshold),('default_0',0.)]:
                    for group in ['ALL',*generators]:
                        ix=valid if group=='ALL' else valid&(gen==group)
                        dest.append(dict(detector=det,size=size,seed=seed,method='full_response',checkpoint=path.name,epoch=int(saved['epoch']),operating_point=op,group=group,threshold=th,**metrics(y[ix],ss[ix],th)))
                print('EXTERNAL',det,size,seed,path.name,round(time.time()-started,1),flush=True)
    pd.DataFrame(allmetrics).to_csv(out/'model_metrics.csv',index=False);pd.DataFrame(diagnostic).to_csv(out/'epoch_diagnostics.csv',index=False)
    np.save(out/'selected_model_scores.npy',np.stack(allscore,axis=1));dump(out/'conditions.json',catalog)
    pd.DataFrame([dict(generator=g,source_N=int((gen==g).sum()),valid_N=int((valid&(gen==g)).sum()),excluded_N=int((~valid&(gen==g)).sum())) for g in generators]).to_csv(out/'coverage.csv',index=False)
    dump(out/'summary.json',dict(status='COMPLETE',valid_N=int(valid.sum()),excluded_N=int((~valid).sum()),selected_models=len(catalog),seconds=time.time()-started,scores_sha256=sha(out/'selected_model_scores.npy'),test_fitting=False,test_selection=False,test_calibration=False,feature_array_sha256=meta['feature_array_sha256']))
if __name__=='__main__':main()
