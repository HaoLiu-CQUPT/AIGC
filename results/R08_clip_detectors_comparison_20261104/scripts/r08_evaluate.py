from r07_common import *
from r07_model import Model
from r07_metrics import metrics,MEASURES
import numpy as np,pandas as pd,torch,joblib
COUNTS=['N','real_n','fake_n','TN','FP','FN','TP']

def main():
    lock();det,scope=sys.argv[1:3];torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    freeze=json.loads((ROOT/'development_freeze.json').read_text())
    for file,digest in freeze['files'].items():assert sha(ROOT/file)==digest,file
    rr=rows(ROOT/(scope+'_manifest.jsonl'));valid=np.load(ROOT/('common_valid.npy' if scope=='development' else 'external_common_valid.npy'));good=np.flatnonzero(valid)
    if scope=='development':valid&=np.array([r['role']=='validation' for r in rr]);good=np.flatnonzero(valid)
    y=np.array([r['label'] for r in rr]);gen=np.array([r.get('generator','DDA_validation') for r in rr]);generators=sorted(set(gen[valid]));d=CFG['detectors'][det]
    folder=ROOT/(scope+'_features')/det;h=np.load(folder/'features.npy',mmap_mode='r');raw=np.load(folder/'logits.npy',mmap_mode='r');meta=json.loads((folder/'completion.json').read_text())
    assert sha(folder/'features.npy')==meta['features_sha256'] and sha(folder/'logits.npy')==meta['logits_sha256']
    out=ROOT/(scope+'_evaluation')/det;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():return
    records=[];by={};conditions=[];start=time.time()
    def collect(method,seed,score,epoch=0):
        assert np.isfinite(score[valid]).all()
        dest=out/f'{method}_seed{seed}_scores.npy';np.save(dest,score)
        result=[]
        for group in ['ALL',*generators]:
            mask=valid if group=='ALL' else valid&(gen==group);m=metrics(y[mask],score[mask]);assert sum(m[k] for k in ['TN','FP','FN','TP'])==m['N']
            result.append(dict(scope=scope,detector=det,method=method,seed=seed,epoch=epoch,group=group,operating_point='fixed_probability_0.5',threshold_logit=0,**m))
        macro=dict(result[0],group='MACRO')
        for key in MEASURES:macro[key]=float(np.mean([r[key] for r in result[1:]]))
        for key in COUNTS:macro[key]=None
        result.append(macro);records.extend(result);by[method,seed]={r['group']:r for r in result}
        conditions.append(dict(method=method,seed=seed,epoch=epoch,score_path=str(dest.relative_to(ROOT)),score_sha256=sha(dest)))
    for col,name in [(14,'native_full'),(0,'native_aligned')]:collect(name,0,np.asarray(raw[:,col],float))
    for item in freeze['catalog']:
        if item['detector']!=det:continue
        task=ROOT/item['task'];saved=torch.load(task/('best_'+item['selection']+'.pt'),map_location='cpu')
        net=Model(d,'single_j80' if item['variant']=='r05_legacy_bce' else item['variant'],CFG['qualities']).to('cuda:0');net.load_state_dict(saved['state_dict']);net.eval();scaler=joblib.load(task/'scaler.joblib');score=np.full(len(rr),np.nan,np.float32)
        with torch.inference_mode():
            for off in range(0,len(good),256):
                ii=good[off:off+256];inp=scaler.transform(np.asarray(h[ii]).reshape(-1,d)).reshape(-1,14,d).astype('float32');score[ii]=net(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
            probe=good[:16];inp=scaler.transform(np.asarray(h[probe]).reshape(-1,d)).reshape(-1,14,d).astype('float32');replay=net(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
        assert np.allclose(replay,score[probe],atol=2e-5,rtol=2e-5)
        collect(item['variant'],item['seed'],score,item['epoch']);conditions[-1]['reload_max_abs_difference']=float(np.max(np.abs(replay-score[probe])))
        dump(out/'progress.json',dict(models_done=len(conditions)-2,models_total=len(CFG['variants'])*len(CFG['seeds']),seconds=time.time()-start));print('EVALUATED',det,scope,item['variant'],item['seed'],flush=True)
        del net;torch.cuda.empty_cache()
    differences=[]
    for (method,seed),current in by.items():
        if seed==0:continue
        for reference,refseed in [('native_full',0),('r05_legacy_bce',seed),('single_j80',seed)]:
            for group,m in current.items():
                ref=by[reference,refseed][group]
                differences.append(dict(scope=scope,detector=det,method=method,seed=seed,group=group,reference=reference,**{'delta_'+k:None if m[k] is None else m[k]-ref[k] for k in MEASURES+COUNTS}))
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False);pd.DataFrame(differences).to_csv(out/'paired_differences.csv',index=False);dump(out/'conditions.json',conditions)
    dump(out/'summary.json',dict(status='COMPLETE',scope=scope,detector=det,valid=int(valid.sum()),models=len(conditions)-2,metrics_rows=len(records),metrics_sha256=sha(out/'metrics.csv'),differences_sha256=sha(out/'paired_differences.csv'),seconds=time.time()-start,test_selection=False,test_fitting=False))
if __name__=='__main__':main()
