from r05_common import *
from r05_metrics import metrics,threshold
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import StandardScaler
import torch
from r05_model import ResponseModel
def main():
    check_lock();det=sys.argv[1];torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rr=rows(ROOT/'data_manifest.jsonl');n=len(rr);d=CONFIG['detectors'][det];y=np.array([r['label'] for r in rr],int)
    valid=np.load(ROOT/'common_valid.npy');role=np.array([r['role'] for r in rr]);groups=np.array([r['content_group'] for r in rr]);raw=np.load(ROOT/'features'/det/'raw_logits.npy',mmap_mode='r')
    folder=ROOT/'features'/det;summary=json.loads((folder/'summary.json').read_text())
    assert sha(folder/'features.npy')==summary['feature_array_sha256'];assert sha(folder/'raw_logits.npy')==summary['raw_array_sha256']
    h=np.load(folder/'features.npy',mmap_mode='r');subsets=json.loads((ROOT/'training_subsets.json').read_text())
    va=valid&(role=='validation');cal=valid&(role=='calibration');assert va.any() and cal.any()
    assert len(set(y[va]))==2 and len(set(y[cal]))==2
    device='cuda:0';start=time.time();yy=torch.tensor(y,dtype=torch.float32,device=device)
    completed=[]
    for size,subset in subsets.items():
        tr=valid&(role=='train')&np.isin(groups,subset['group_ids']);assert tr.any() and len(set(y[tr]))==2
        assert set(groups[tr]).isdisjoint(groups[va]) and set(groups[tr]).isdisjoint(groups[cal]) and set(groups[va]).isdisjoint(groups[cal])
        scaler=StandardScaler().fit(np.asarray(h[tr]).reshape(-1,d))
        # Invalid entries never enter model fitting, validation or calibration.
        hx=np.zeros(h.shape,dtype=np.float32)
        for off in range(0,n,8192):
            ix=np.arange(off,min(n,off+8192));ix=ix[valid[ix]]
            if len(ix):hx[ix]=scaler.transform(np.asarray(h[ix]).reshape(-1,d)).reshape(-1,3,d).astype(np.float32)
        xx=torch.from_numpy(hx).to(device);del hx
        weights=len(y[tr])/(2*np.bincount(y[tr],minlength=2));ww=torch.tensor(weights,dtype=torch.float32,device=device)
        ti=np.flatnonzero(tr);vi=np.flatnonzero(va);ci=np.flatnonzero(cal)
        tt=torch.tensor(ti,device=device);vt=torch.tensor(vi,device=device);ct=torch.tensor(ci,device=device)
        for seed in CONFIG['seeds']:
            out=ROOT/'tasks'/det/f'{size}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
            if (out/'result.json').exists():completed.append(json.loads((out/'result.json').read_text()));continue
            before=time.time();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
            net=ResponseModel(d,CONFIG['architecture']).to(device);opt=torch.optim.Adam(net.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
            best=float('inf');selected=0;bad=0;steps=0;history=[]
            joblib.dump(scaler,out/'scaler.joblib')
            meta=dict(detector=det,size=size,seed=seed,train_images=int(tr.sum()),validation_images=int(va.sum()),calibration_images=int(cal.sum()),train_content_groups=len(set(groups[tr])),validation_content_groups=len(set(groups[va])),calibration_content_groups=len(set(groups[cal])),train_class_counts=np.bincount(y[tr],minlength=2).tolist(),class_weights=weights.tolist(),parameter_count=sum(p.numel() for p in net.parameters()),max_epochs=CONFIG['max_epochs'],patience=CONFIG['patience'],optimizer='Adam',lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'],batch_size=CONFIG['batch_size'],scheduler=None,loss=CONFIG['loss'],selection='lowest held-out DDA validation balanced BCE; no refit on validation/calibration',manifest_sha256=sha(ROOT/'data_manifest.jsonl'),scaler_sha256=sha(out/'scaler.joblib'),feature_array_sha256=summary['feature_array_sha256'],code_lock_sha256=sha(ROOT/'code_lock.json'))
            dump(out/'training_config.json',meta)
            def predict(ix):
                net.eval();ans=[]
                with torch.inference_mode():
                    for begin in range(0,len(ix),4096):ans.append(net(xx[ix[begin:begin+4096]])[0])
                return torch.cat(ans)
            def loss_eval(ss,indices):
                ll=torch.nn.functional.binary_cross_entropy_with_logits(ss,yy[indices],reduction='none');w=ww[yy[indices].long()]
                return float((ll*w).sum()/w.sum())
            for epoch in range(1,CONFIG['max_epochs']+1):
                tick=time.time();net.train();perm=torch.tensor(rng.permutation(ti),device=device);total=0
                for begin in range(0,len(perm),CONFIG['batch_size']):
                    ix=perm[begin:begin+CONFIG['batch_size']];opt.zero_grad(set_to_none=True);s,_=net(xx[ix])
                    loss=(torch.nn.functional.binary_cross_entropy_with_logits(s,yy[ix],reduction='none')*ww[yy[ix].long()]).mean()
                    assert torch.isfinite(loss);loss.backward();opt.step();total+=float(loss)*len(ix);steps+=1
                ts=predict(tt);vs=predict(vt);tl=loss_eval(ts,tt);vl=loss_eval(vs,vt)
                improved=vl<best-CONFIG['min_delta']
                if improved:
                    best=vl;selected=epoch;bad=0
                    torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch=epoch,validation_BCE=vl,meta=meta),out/'best.pt')
                else:bad+=1
                if epoch in CONFIG['checkpoint_epochs']:torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch=epoch,meta=meta),out/f'epoch_{epoch}.pt')
                rec=dict(epoch=epoch,train_batch_weighted_mean_BCE=total/len(ti),train_normalized_weighted_BCE=tl,validation_normalized_weighted_BCE=vl,lr=opt.param_groups[0]['lr'],optimizer_steps=steps,images_seen=epoch*len(ti),epoch_seconds=time.time()-tick,elapsed_seconds=time.time()-before,best_epoch=selected,bad_epochs=bad)
                rec.update({'train_'+k:v for k,v in metrics(y[tr],ts.detach().cpu().numpy()).items()});rec.update({'validation_'+k:v for k,v in metrics(y[va],vs.detach().cpu().numpy()).items()})
                history.append(rec);pd.DataFrame(history).to_csv(out/'history.csv',index=False)
                dump(ROOT/f'training_progress_{det}.json',dict(size=size,seed=seed,epoch=epoch,best_epoch=selected,train_BCE=tl,validation_BCE=vl,steps=steps,elapsed_seconds=time.time()-start))
                if epoch==1 or epoch%10==0:print('TRAIN',det,size,seed,epoch,'best',selected,'BCE',round(tl,6),round(vl,6),flush=True)
                if bad>=CONFIG['patience']:break
            checkpoint=torch.load(out/'best.pt',map_location='cpu');net.load_state_dict(checkpoint['state_dict']);cs=predict(ct).cpu().numpy();th=threshold(cs[y[cal]==0])
            # Check serialized model/scaler on fixed validation rows against in-memory pipeline.
            probe=vi[:16];other=ResponseModel(d,CONFIG['architecture']).to(device);other.load_state_dict(torch.load(out/'best.pt',map_location='cpu')['state_dict']);other.eval()
            reloaded=joblib.load(out/'scaler.joblib');inp=reloaded.transform(np.asarray(h[probe]).reshape(-1,d)).reshape(-1,3,d).astype(np.float32)
            with torch.inference_mode():a=other(torch.tensor(inp,device=device))[0].cpu().numpy();b=predict(torch.tensor(probe,device=device)).cpu().numpy()
            assert np.allclose(a,b,atol=1e-5,rtol=1e-5),'checkpoint/scaler replay failed'
            result={**meta,'status':'COMPLETE','epochs_executed':epoch,'selected_epoch':selected,'early_stopped':bad>=CONFIG['patience'],'best_validation_BCE':best,'optimizer_steps':steps,'seconds':time.time()-before,'threshold':th,'calibration_real_N':int(((y==0)&cal).sum()),'calibration_FP':int((cs[y[cal]==0]>th).sum()),'calibration_metrics_dev_fpr5':metrics(y[cal],cs,th),'model_sha256':sha(out/'best.pt'),'reload_max_abs_difference':float(np.max(np.abs(a-b)))}
            dump(out/'result.json',result);np.savez_compressed(out/'calibration_predictions.npz',id=np.array([r['id'] for r in rr])[cal],score=cs,label=y[cal]);completed.append(result)
            print('TRAIN_COMPLETE',det,size,seed,'epochs',epoch,'selected',selected,round(time.time()-before,1),flush=True)
        del xx;torch.cuda.empty_cache()
    native=[]
    for slot,name in [(0,'original_head_aligned'),(3,'original_head_full')]:
        ss=np.asarray(raw[cal,slot],float);th=threshold(ss[y[cal]==0]);native.append(dict(detector=det,method=name,raw_slot=slot,threshold=th,calibration_real_N=int(((y==0)&cal).sum()),calibration_FP=int((ss[y[cal]==0]>th).sum())))
    dump(ROOT/f'native_calibration_{det}.json',native)
    dump(ROOT/f'training_summary_{det}.json',dict(status='COMPLETE',tasks=len(completed),seconds=time.time()-start,results=completed))
if __name__=='__main__':main()
