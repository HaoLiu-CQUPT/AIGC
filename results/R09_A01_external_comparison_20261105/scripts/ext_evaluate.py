from r07_common import *
import numpy as np,pandas as pd,torch,joblib
from r07_model import Model
from r07_metrics import metrics,MEASURES

def main():
    lock();det=sys.argv[1];torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sample=json.loads((ROOT/'sample_lock.json').read_text());assert sha(ROOT/'selected_checkpoint_catalog.json')==sample['checkpoint_catalog_sha256'];assert sha(ROOT/'data_manifest.jsonl')==sample['manifest_sha256']
    rr=rows(ROOT/'data_manifest.jsonl');sourceix=np.array([r['source_index'] for r in rr]);valid=np.load(ROOT/'common_valid.npy');good=np.flatnonzero(valid);y=np.array([r['label'] for r in rr]);gen=np.array([r['generator'] for r in rr]);generators=sorted(set(gen));d=CFG['detectors'][det]
    out=ROOT/'external'/det;out.mkdir(parents=True,exist_ok=True);records=[];bycondition={};score_arrays={};conditions=[];start=time.time()
    def collect(method,seed,score,epoch=0):
        result=[]
        for group in ['ALL',*generators]:
            mask=valid if group=='ALL' else valid&(gen==group);m=metrics(y[mask],score[mask]);assert m['TN']+m['FP']+m['FN']+m['TP']==m['N']
            assert m['FP']==int(np.count_nonzero((y[mask]==0)&(score[mask]>0)))
            result.append(dict(detector=det,method=method,seed=seed,epoch=epoch,group=group,operating_point='fixed_probability_0.5',threshold_logit=0,**m))
        macro=dict(result[0],group='MACRO')
        for key in MEASURES:macro[key]=float(np.mean([r[key] for r in result[1:]]))
        for key in ['N','real_n','fake_n','TN','FP','FN','TP']:macro[key]=None
        result.append(macro);records.extend(result);bycondition[method,seed]={r['group']:r for r in result}
    raw=np.load(SOURCE/'features'/det/'raw_logits.npy',mmap_mode='r')
    for slot,name in [(3,'native_full'),(0,'native_aligned')]:collect(name,0,np.asarray(raw[sourceix,slot],float))
    old=Path(CFG['old_framework']);oldfolder=old/'external'/det;assert sha(oldfolder/'selected_model_scores.npy')==sample['dependencies'][str(oldfolder/'selected_model_scores.npy')];assert sha(oldfolder/'conditions.json')==sample['dependencies'][str(oldfolder/'conditions.json')]
    oldscores=np.load(oldfolder/'selected_model_scores.npy',mmap_mode='r');oldconditions=json.loads((oldfolder/'conditions.json').read_text())
    for col,condition in enumerate(oldconditions):
        if str(condition['size'])!='50000':continue
        assert sha(condition['model'])==condition['model_sha256'];score=np.asarray(oldscores[sourceix,col],float);collect('R05_frozen_old_framework',int(condition['seed']),score,int(condition['selected_epoch']))
    h=np.load(ROOT/'features'/det/'features.npy',mmap_mode='r');featuremeta=json.loads((ROOT/'features'/det/'completion.json').read_text());assert sha(ROOT/'features'/det/'features.npy')==featuremeta['features_sha256']
    catalog=[r for r in json.loads((ROOT/'selected_checkpoint_catalog.json').read_text()) if r['detector']==det]
    for item in catalog:
        assert sha(item['checkpoint'])==item['model_sha256'] and sha(item['scaler'])==item['scaler_sha256'] and sha(item['training_result'])==item['training_result_sha256']
        net=Model(d,item['variant'],CFG['qualities']).to('cuda:0');saved=torch.load(item['checkpoint'],map_location='cpu');net.load_state_dict(saved['state_dict']);net.eval();scaler=joblib.load(item['scaler']);score=np.full(len(rr),np.nan,np.float32)
        with torch.inference_mode():
            for off in range(0,len(good),256):
                ii=good[off:off+256];inp=scaler.transform(np.asarray(h[ii]).reshape(-1,d)).reshape(-1,h.shape[1],d).astype('float32');score[ii]=net(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
        # A different inference batch size must replay the same frozen classifier.
        probe=good[:16];inp=scaler.transform(np.asarray(h[probe]).reshape(-1,d)).reshape(-1,h.shape[1],d).astype('float32')
        with torch.inference_mode():replay=net(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
        assert np.allclose(replay,score[probe],atol=2e-5,rtol=2e-5)
        dest=out/f"{item['variant']}_seed{item['seed']}_scores.npy";np.save(dest,score);collect(item['variant'],item['seed'],score,item['epoch']);conditions.append(dict(item,scores_sha256=sha(dest),reload_max_abs_difference=float(np.max(np.abs(replay-score[probe])))))
        dump(out/'progress.json',dict(detector=det,models_done=len(conditions),models_total=len(catalog),seconds=time.time()-start));print('EVALUATED',det,item['variant'],item['seed'],flush=True)
        del net;torch.cuda.empty_cache()
    differences=[]
    for item in catalog:
        current=bycondition[item['variant'],item['seed']]
        for reference,key in [('native_full',('native_full',0)),('R05_frozen_old_framework',('R05_frozen_old_framework',item['seed'])),('single_j80_same_R07_training',('single_j80',item['seed']))]:
            for group,m in current.items():differences.append(dict(detector=det,method=item['variant'],seed=item['seed'],group=group,reference=reference,**{'delta_'+k:m[k]-bycondition[key][group][k] for k in MEASURES}))
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False);pd.DataFrame(differences).to_csv(out/'paired_differences.csv',index=False);dump(out/'conditions.json',conditions)
    dump(out/'summary.json',dict(status='COMPLETE',detector=det,models=len(catalog),valid=int(valid.sum()),new_excluded=int((~valid).sum()),seconds=time.time()-start,metrics_rows=len(records),test_fitting=False,test_selection=False,test_calibration=False,metrics_sha256=sha(out/'metrics.csv'),differences_sha256=sha(out/'paired_differences.csv')))
if __name__=='__main__':main()
