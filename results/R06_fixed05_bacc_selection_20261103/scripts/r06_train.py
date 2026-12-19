from r06_common import *
import numpy as np,pandas as pd,torch,joblib
from sklearn.preprocessing import StandardScaler
from r06_model import ResponseModel
from r06_metrics import metrics

def main():
    lock();det=sys.argv[1];torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rr=rows(SOURCE/'data_manifest.jsonl');assert sha(SOURCE/'data_manifest.jsonl')==json.loads((SOURCE/'audit_summary.json').read_text())['manifest_sha256']
    y=np.array([r['label'] for r in rr]);roles=np.array([r['role'] for r in rr]);groups=np.array([r['content_group'] for r in rr]);valid=np.load(SOURCE/'common_valid.npy')
    va=valid&(roles=='validation');assert va.sum()==5000
    summary=json.loads((SOURCE/'features'/det/'summary.json').read_text());hp=SOURCE/'features'/det/'features.npy';assert sha(hp)==summary['feature_array_sha256']
    h=np.load(hp,mmap_mode='r');d=CFG['detectors'][det];subsets=json.loads((SOURCE/'training_subsets.json').read_text());results=[]
    for size in CFG['train_targets']:
        tr=valid&(roles=='train')&np.isin(groups,subsets[str(size)]['group_ids']);assert tr.sum()==size
        assert set(groups[tr]).isdisjoint(groups[va]) and set(groups[tr|va]).isdisjoint(groups[roles=='calibration'])
        scaler=StandardScaler().fit(np.asarray(h[tr]).reshape(-1,d))
        indices=np.flatnonzero(tr|va);trainmask=tr[indices];valmask=va[indices];small_y=y[indices]
        xx=torch.from_numpy(scaler.transform(np.asarray(h[indices]).reshape(-1,d)).reshape(-1,3,d).astype('float32')).to('cuda:0')
        yy=torch.tensor(small_y,dtype=torch.float32,device='cuda:0');ti=np.flatnonzero(trainmask);vi=np.flatnonzero(valmask)
        weights=len(ti)/(2*np.bincount(small_y[ti],minlength=2));ww=torch.tensor(weights,dtype=torch.float32,device='cuda:0')
        for seed in CFG['seeds']:
            out=ROOT/'tasks'/det/f'{size}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
            if (out/'result.json').exists():results.append(json.loads((out/'result.json').read_text()));continue
            start=time.time();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
            net=ResponseModel(d,'pre_x_concat').to('cuda:0');opt=torch.optim.Adam(net.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
            joblib.dump(scaler,out/'scaler.joblib')
            meta=dict(detector=det,size=size,seed=seed,train_images=len(ti),validation_images=len(vi),calibration_images_used=0,train_content_groups=len(set(groups[tr])),validation_content_groups=len(set(groups[va])),train_class_counts=np.bincount(small_y[ti],minlength=2).tolist(),class_weights=weights.tolist(),parameter_count=sum(p.numel() for p in net.parameters()),trainable='our P,E_J,E_R,fusion_mlp only; detector/heads/adapters frozen',optimizer=CFG['optimizer'],learning_rate=CFG['learning_rate'],weight_decay=CFG['weight_decay'],batch_size=CFG['batch_size'],scheduler=None,max_epochs=CFG['max_epochs'],patience=CFG['patience'],loss=CFG['loss'],selection=CFG['selection'],early_stopping=CFG['early_stopping'],feature_sha256=summary['feature_array_sha256'],manifest_sha256=sha(SOURCE/'data_manifest.jsonl'),scaler_sha256=sha(out/'scaler.joblib'),code_lock_sha256=sha(ROOT/'code_lock.json'))
            dump(out/'training_config.json',meta);history=[];best_key=None;best_bce=float('inf');peak=-1.;bad=0;steps=0
            def predict(ids):
                net.eval()
                with torch.inference_mode():return torch.cat([net(xx[ii])[0] for ii in [ids[k:k+4096] for k in range(0,len(ids),4096)]])
            def bce(s,ids):
                w=ww[yy[ids].long()];return float((torch.nn.functional.binary_cross_entropy_with_logits(s,yy[ids],reduction='none')*w).sum()/w.sum())
            for epoch in range(1,CFG['max_epochs']+1):
                tick=time.time();net.train();perm=rng.permutation(ti);batch_total=0.
                for off in range(0,len(perm),CFG['batch_size']):
                    ids=perm[off:off+CFG['batch_size']];opt.zero_grad(set_to_none=True);s,_=net(xx[ids]);loss=(torch.nn.functional.binary_cross_entropy_with_logits(s,yy[ids],reduction='none')*ww[yy[ids].long()]).mean()
                    assert torch.isfinite(loss);loss.backward();opt.step();steps+=1;batch_total+=float(loss)*len(ids)
                ts=predict(ti);vs=predict(vi);tl=bce(ts,ti);vl=bce(vs,vi)
                tm=metrics(small_y[ti],ts.cpu().numpy());vm=metrics(small_y[vi],vs.cpu().numpy())
                # The denominator is constant within this validation set. Compare integers
                # so mathematically equal BACC values cannot differ through float addition.
                numerator=vm['TN']*vm['fake_n']+vm['TP']*vm['real_n'];key=(numerator,-vl)
                if numerator>peak:peak=numerator;bad=0
                else:bad+=1
                saved=dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch=epoch,validation_metrics=vm,validation_BCE=vl,meta=meta)
                if best_key is None or key>best_key:best_key=key;torch.save(saved,out/'best_bacc.pt')
                if vl<best_bce:best_bce=vl;torch.save(saved,out/'best_bce.pt')
                record=dict(epoch=epoch,train_batch_BCE=batch_total/len(ti),train_BCE=tl,validation_BCE=vl,lr=opt.param_groups[0]['lr'],optimizer_steps=steps,images_seen=epoch*len(ti),epoch_seconds=time.time()-tick,elapsed_seconds=time.time()-start,bad_epochs=bad)
                record.update({'train_'+k:v for k,v in tm.items()});record.update({'validation_'+k:v for k,v in vm.items()});history.append(record)
                pd.DataFrame(history).to_csv(out/'history.csv',index=False);dump(ROOT/f'training_progress_{det}.json',dict(detector=det,size=size,seed=seed,epoch=epoch,validation_BACC=vm['BACC'],validation_BCE=vl,best_BACC=peak/(2*vm['real_n']*vm['fake_n']),bad_epochs=bad,seconds=time.time()-start))
                if epoch==1 or epoch%10==0:print('TRAIN',det,size,seed,epoch,'BACC',vm['BACC'],'BCE',vl,'bad',bad,flush=True)
                if bad>=CFG['patience']:break
            selections={}
            for name in ['bacc','bce']:
                path=out/f'best_{name}.pt';saved=torch.load(path,map_location='cpu');net.load_state_dict(saved['state_dict']);pred=predict(vi).cpu().numpy()
                inp=scaler.transform(np.asarray(h[indices[vi[:32]]]).reshape(-1,d)).reshape(-1,3,d).astype('float32')
                replay=ResponseModel(d,'pre_x_concat').to('cuda:0');replay.load_state_dict(saved['state_dict']);replay.eval()
                with torch.inference_mode():check=replay(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
                assert np.allclose(check,pred[:32],atol=1e-5,rtol=1e-5)
                selections[name]=dict(epoch=int(saved['epoch']),validation_BCE=saved['validation_BCE'],validation_metrics=metrics(small_y[vi],pred),model_sha256=sha(path),reload_max_abs_difference=float(np.max(np.abs(check-pred[:32]))))
            result=dict(meta,status='COMPLETE',epochs_executed=epoch,optimizer_steps=steps,seconds=time.time()-start,early_stopped=bad>=CFG['patience'],selections=selections)
            dump(out/'result.json',result);results.append(result);print('DONE',det,size,seed,selections['bacc']['epoch'],flush=True)
        del xx;torch.cuda.empty_cache()
    dump(ROOT/f'training_summary_{det}.json',dict(status='COMPLETE',tasks=len(results),results=results))
if __name__=='__main__':main()
