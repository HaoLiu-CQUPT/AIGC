from r07_common import *
import numpy as np,pandas as pd,torch,joblib
from sklearn.preprocessing import StandardScaler
from r07_model import Model,supcon,relative
from r07_metrics import metrics

def batches(indices,groups,rng,batch_size):
    pending=rng.permutation(indices).tolist()
    while pending:
        deferred=[];current=[];seen=set()
        for i in pending:
            if groups[i] in seen:deferred.append(i);continue
            current.append(i);seen.add(groups[i])
            if len(current)==batch_size:yield np.array(current);current=[];seen=set()
        if current:yield np.array(current)
        pending=deferred

def main():
    lock();det=sys.argv[1];torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True
    rr=rows(ROOT/'data_manifest.jsonl');valid=np.load(ROOT/'common_valid.npy');selected=np.flatnonzero(valid)
    y=np.array([r['label'] for r in rr])[selected];groups=np.array([r['content_group'] for r in rr])[selected];role=np.array([r['role'] for r in rr])[selected];ti=np.flatnonzero(role=='train');vi=np.flatnonzero(role=='validation')
    assert len(ti)>0 and len(vi)>0 and set(groups[ti]).isdisjoint(groups[vi]);assert all(r['role']!='calibration' for r in rr)
    folder=ROOT/'development_features'/det;featuremeta=json.loads((folder/'completion.json').read_text());assert sha(folder/'features.npy')==featuremeta['features_sha256']
    h=np.load(folder/'features.npy',mmap_mode='r');d=CFG['detectors'][det];scaler=StandardScaler().fit(np.asarray(h[selected[ti]][:,[0,1+CFG['qualities'].index(80),13]]).reshape(-1,d))
    xx=torch.empty((len(selected),h.shape[1],d),device='cuda:0',dtype=torch.float32)
    for off in range(0,len(selected),2048):
        ii=selected[off:off+2048];arr=scaler.transform(np.asarray(h[ii]).reshape(-1,d)).reshape(-1,h.shape[1],d).astype('float32');xx[off:off+len(ii)]=torch.from_numpy(arr).to('cuda:0')
    yy=torch.tensor(y,dtype=torch.float32,device='cuda:0');weights=len(ti)/(2*np.bincount(y[ti],minlength=2));ww=torch.tensor(weights,dtype=torch.float32,device='cuda:0');results=[]
    for variant in CFG['variants']:
        for seed in CFG['seeds']:
            out=ROOT/'tasks'/det/f'{variant}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
            if (out/'result.json').exists():results.append(json.loads((out/'result.json').read_text()));continue
            legacy=variant=='r05_legacy_bce';start=time.time();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
            net=Model(d,'single_j80' if variant=='r05_legacy_bce' else variant,CFG['qualities']).to('cuda:0');opt=torch.optim.Adam(net.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay']);joblib.dump(scaler,out/'scaler.joblib')
            active_sup=variant.endswith('_supcon') or variant.endswith('_both');active_rel=variant.endswith('_relative') or variant.endswith('_both')
            meta=dict(detector=det,variant=variant,seed=seed,train_images=len(ti),validation_images=len(vi),calibration_images_used=0,train_content_groups=len(set(groups[ti])),validation_content_groups=len(set(groups[vi])),class_weights=weights.tolist(),train_class_counts=np.bincount(y[ti],minlength=2).tolist(),parameter_count=sum(p.numel() for p in net.parameters()),trainable='our projection, JPEG/reconstruction relation encoders, sequence/fusion modules only; full detector/head/adapters frozen',optimizer=CFG['optimizer'],learning_rate=CFG['learning_rate'],weight_decay=CFG['weight_decay'],batch_size=CFG['batch_size'],scheduler=None,max_epochs=CFG['max_epochs'],patience=CFG['patience'],selection=('minimum validation BCE, R05 legacy training/early stopping' if legacy else CFG['selection']),loss='balanced BCE + scheduled SupCon/relative as specified',supcon_active=active_sup,relative_active=active_rel,lambda_max_each=CFG['contrast_weight_max_each'],lambda_ramp_epochs=CFG['contrast_ramp_epochs'],supcon_temperature=CFG['supcon_temperature'],relative_margin=CFG['relative_margin'],group_unique_train_batches=not legacy,manifest_sha256=sha(ROOT/'data_manifest.jsonl'),features_sha256=featuremeta['features_sha256'],scaler_sha256=sha(out/'scaler.joblib'),code_lock_sha256=sha(ROOT/'code_lock.json'))
            dump(out/'training_config.json',meta);history=[];peak=-1.;best_key=None;best_bce=float('inf');bad=0;steps=0
            def aux(rep,z,ids):
                if not active_sup and not active_rel:return rep.sum()*0,rep.sum()*0
                su=supcon(rep,yy[ids],CFG['supcon_temperature']);re=relative(z,yy[ids],net.jpeg_slots,CFG['relative_margin']) if z is not None else rep.sum()*0
                return su,re
            def evaluate(ids):
                net.eval();score=np.empty(len(y));tot=0.;den=0.;su=0.;re=0.;count=0
                with torch.inference_mode():
                    for ix in ([ids[k:k+4096] for k in range(0,len(ids),4096)] if legacy else batches(ids,groups,np.random.default_rng(0),CFG['batch_size'])):
                        assert legacy or len(set(groups[ix]))==len(ix);s,r,z=net(xx[ix]);w=ww[yy[ix].long()];loss=torch.nn.functional.binary_cross_entropy_with_logits(s,yy[ix],reduction='none');a,b=aux(r,z,ix)
                        tot+=float((loss*w).sum());den+=float(w.sum());su+=float(a)*len(ix);re+=float(b)*len(ix);count+=len(ix);score[ix]=s.cpu().numpy()
                return dict(BCE=tot/den,supcon=su/count,relative=re/count,**metrics(y[ids],score[ids])),score
            for epoch in range(1,CFG['max_epochs']+1):
                tick=time.time();lam=CFG['contrast_weight_max_each']*min(1.,(epoch-1)/CFG['contrast_ramp_epochs']);ls=lam if active_sup else 0.;lr=lam if active_rel else 0.;net.train();batch_sums=np.zeros(4);seen=0
                perm=rng.permutation(ti) if legacy else None
                for ids in ([perm[k:k+CFG['batch_size']] for k in range(0,len(perm),CFG['batch_size'])] if legacy else batches(ti,groups,rng,CFG['batch_size'])):
                    assert legacy or len(set(groups[ids]))==len(ids);opt.zero_grad(set_to_none=True);s,r,z=net(xx[ids]);ce=(torch.nn.functional.binary_cross_entropy_with_logits(s,yy[ids],reduction='none')*ww[yy[ids].long()]).mean();su,re=aux(r,z,ids);loss=ce+ls*su+lr*re
                    assert torch.isfinite(loss);loss.backward();opt.step();steps+=1;seen+=len(ids);batch_sums+=np.array([float(ce),float(su),float(re),float(loss)])*len(ids)
                assert seen==len(ti);tm,_=evaluate(ti);vm,_=evaluate(vi);numerator=vm['TN']*vm['fake_n']+vm['TP']*vm['real_n'];key=(numerator,-vm['BCE'])
                if legacy:
                    if vm['BCE']<best_bce:bad=0
                    else:bad+=1
                    peak=max(peak,numerator)
                elif numerator>peak:peak=numerator;bad=0
                else:bad+=1
                saved=dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch=epoch,validation_metrics=vm,meta=meta)
                if best_key is None or key>best_key:best_key=key;torch.save(saved,out/'best_bacc.pt')
                if vm['BCE']<best_bce:best_bce=vm['BCE'];torch.save(saved,out/'best_bce.pt')
                rec=dict(epoch=epoch,lambda_supcon=ls,lambda_relative=lr,train_batch_BCE=batch_sums[0]/seen,train_batch_supcon=batch_sums[1]/seen,train_batch_relative=batch_sums[2]/seen,train_batch_total_loss=batch_sums[3]/seen,train_total_loss=tm['BCE']+ls*tm['supcon']+lr*tm['relative'],validation_total_loss=vm['BCE']+ls*vm['supcon']+lr*vm['relative'],lr=opt.param_groups[0]['lr'],optimizer_steps=steps,images_seen=epoch*len(ti),bad_epochs=bad,epoch_seconds=time.time()-tick,elapsed_seconds=time.time()-start)
                rec.update({'train_'+k:v for k,v in tm.items()});rec.update({'validation_'+k:v for k,v in vm.items()});history.append(rec);pd.DataFrame(history).to_csv(out/'history.csv',index=False)
                dump(ROOT/f'training_progress_{det}.json',dict(detector=det,variant=variant,seed=seed,epoch=epoch,validation_BACC=vm['BACC'],validation_BCE=vm['BCE'],best_BACC=peak/(2*vm['real_n']*vm['fake_n']),lambda_supcon=ls,lambda_relative=lr,bad_epochs=bad,seconds=time.time()-start))
                if epoch==1 or epoch%10==0:print('TRAIN',det,variant,seed,epoch,'BACC',vm['BACC'],'BCE',vm['BCE'],'lambda',ls,lr,flush=True)
                if bad>=CFG['patience']:break
            selections={}
            for name in ['bacc','bce']:
                path=out/f'best_{name}.pt';saved=torch.load(path,map_location='cpu');net.load_state_dict(saved['state_dict']);vm,score=evaluate(vi)
                probe=vi[:16];reloaded=Model(d,'single_j80' if variant=='r05_legacy_bce' else variant,CFG['qualities']).to('cuda:0');reloaded.load_state_dict(saved['state_dict']);reloaded.eval()
                original_probe=np.asarray(h[selected[probe]]);inp=joblib.load(out/'scaler.joblib').transform(original_probe.reshape(-1,d)).reshape(-1,h.shape[1],d).astype('float32')
                with torch.inference_mode():replay=reloaded(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
                assert np.allclose(replay,score[probe],atol=2e-5,rtol=2e-5)
                selections[name]=dict(epoch=int(saved['epoch']),validation_metrics=vm,model_sha256=sha(path),reload_max_abs_difference=float(np.max(np.abs(replay-score[probe]))))
                np.savez_compressed(out/f'validation_predictions_{name}.npz',index=selected[vi],label=y[vi],score=score[vi])
            result=dict(meta,primary_selection=('bce' if legacy else 'bacc'),status='COMPLETE',epochs_executed=epoch,optimizer_steps=steps,seconds=time.time()-start,early_stopped=bad>=CFG['patience'],selections=selections);dump(out/'result.json',result);results.append(result)
            del net,reloaded;torch.cuda.empty_cache()
    dump(ROOT/f'training_summary_{det}.json',dict(status='COMPLETE',tasks=len(results),results=results))
if __name__=='__main__':main()
