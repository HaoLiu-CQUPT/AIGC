from r07_common import *
from r07_legacy import ResponseModel
from r07_metrics import metrics,MEASURES
import numpy as np,pandas as pd,torch,joblib

def main():
    lock();det=sys.argv[1];torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rr=rows(ROOT/'data_manifest.jsonl');valid=np.load(ROOT/'common_valid.npy')&np.array([r['role']=='validation' for r in rr]);ix=np.flatnonzero(valid);src=np.array([r['R05_index'] for r in rr]);d=CFG['detectors'][det];y=np.array([r['label'] for r in rr]);h=np.load(SOURCE/'features'/det/'features.npy',mmap_mode='r')
    out=ROOT/'old_validation'/det;out.mkdir(parents=True,exist_ok=True);records=[]
    for seed in CFG['seeds']:
        task=SOURCE/'tasks'/det/f'50000_seed{seed}';r=json.loads((task/'result.json').read_text());assert sha(task/'best.pt')==r['model_sha256'];assert sha(task/'scaler.joblib')==r['scaler_sha256']
        saved=torch.load(task/'best.pt',map_location='cpu');net=ResponseModel(d,'pre_x_concat').to('cuda:0');net.load_state_dict(saved['state_dict']);net.eval();scaler=joblib.load(task/'scaler.joblib');ss=np.full(len(rr),np.nan,np.float32)
        with torch.inference_mode():
            for off in range(0,len(ix),256):
                ii=ix[off:off+256];a=scaler.transform(np.asarray(h[src[ii]]).reshape(-1,d)).reshape(-1,3,d).astype('float32');ss[ii]=net(torch.from_numpy(a).to('cuda:0'))[0].cpu().numpy()
        np.save(out/f'R05_seed{seed}_scores.npy',ss);m=metrics(y[ix],ss[ix]);records.append(dict(detector=det,method='R05_frozen_old_framework',seed=seed,scope='DDA_validation',epoch=saved['epoch'],**m))
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
    new=pd.read_csv(ROOT/'development_metrics.csv');new=new[(new.detector==det)&((new.seed==0)|((new.selection=='bacc')&(new.variant.isin(CFG['variants']))))].rename(columns={'variant':'method'})
    allm=pd.concat([new,pd.DataFrame(records)],ignore_index=True);allm.to_csv(out/'all_references.csv',index=False);diff=[]
    for _,r in new[new.seed!=0].iterrows():
        for ref,seed in [('native_full',0),('R05_frozen_old_framework',r.seed)]:
            b=allm[(allm.method==ref)&(allm.seed==seed)].iloc[0];diff.append(dict(detector=det,method=r.method,seed=int(r.seed),reference=ref,scope='DDA_validation',**{'delta_'+m:r[m]-b[m] for m in MEASURES}))
    pd.DataFrame(diff).to_csv(out/'paired_differences.csv',index=False)
    dump(out/'summary.json',dict(status='COMPLETE',valid=len(ix),frozen_R05_replayed=True,metrics_sha256=sha(out/'all_references.csv')))
if __name__=='__main__':main()
