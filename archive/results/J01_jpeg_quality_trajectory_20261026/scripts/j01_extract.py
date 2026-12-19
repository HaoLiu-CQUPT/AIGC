from j01_common import *
import numpy as np
from PIL import Image,ImageOps
Image.MAX_IMAGE_PIXELS=None
def main():
    det,physical=sys.argv[1],sys.argv[2];assert det in DETS
    os.environ['CUDA_VISIBLE_DEVICES']=physical
    import torch
    sys.path.insert(0,str(A01/'scripts'))
    from detectors import load_detector
    check_lock();start=time.time();out=ROOT/'features'/det;out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():return
    torch.set_num_threads(2);torch.manual_seed(20261026)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,head,tf,checkpoint,historical=load_detector(det,'cuda:0')
    oldcontract=json.loads((A01/'features'/det/'contract.json').read_text())
    assert str(tf)==oldcontract['transform'];assert sha(checkpoint)==oldcontract['checkpoint_sha256']
    dump(out/'contract.json',dict(detector=det,physical_gpu=physical,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),native_transform=str(tf),dimension=DETS[det],model_state_exact_to_historical=True,TF32=False,dtype='float32',training=False))
    rows=records();image_rows=readcsv(ROOT/'image_manifest.csv');images={(r['id'],int(r['q'])):r for r in image_rows}
    oldrows=readcsv(historical/'feature_manifest.csv');oldmap={(r['id'],r['branch']):r for r in oldrows}
    dependencies=[]
    expected_new=json.loads((A01/'features'/det/'summary.json').read_text())
    for p,expected in [(historical/'features.npy',oldrows[0]['feature_array_sha256']),(A01/'features'/det/'features.npy',expected_new['feature_array_sha256']),(A01/'features'/det/'raw_logits.npy',expected_new['raw_array_sha256'])]:
        actual=sha(p);assert actual==expected,'read-only feature dependency hash mismatch: '+str(p)
        dependencies.append(dict(path=str(p),sha256=actual,bytes=p.stat().st_size))
    writecsv(out/'readonly_dependencies.csv',dependencies)
    oldh=np.load(historical/'features.npy',mmap_mode='r')
    ah=np.load(A01/'features'/det/'features.npy',mmap_mode='r');az=np.load(A01/'features'/det/'raw_logits.npy',mmap_mode='r')
    shape=(len(rows),len(QUALITIES),DETS[det]);hp=out/'features.npy';zp=out/'logits.npy'
    existing=hp.exists()
    h=np.lib.format.open_memmap(hp,mode='r+' if existing else 'w+',dtype='float32',shape=shape)
    z=np.lib.format.open_memmap(zp,mode='r+' if existing else 'w+',dtype='float32',shape=shape[:2])
    if not existing:h[:]=np.nan;z[:]=np.nan;h.flush();z.flush()
    done=set();journal=out/'image_journal.jsonl'
    if journal.exists():
        for line in journal.open():
            r=json.loads(line);i=r['row_index'];done.add(i)
            if r['success']:assert hashlib.sha256(h[i].tobytes()+z[i].tobytes()).hexdigest()==r['cache_sha256']
    capture=[];hook=head.register_forward_pre_hook(lambda mod,args:capture.append(args[0]))
    proof=[];failures=[];forward_count=0;reused=0;smoke_splits=set()
    def tensor(path):
        with Image.open(path) as opened:
            rgb=ImageOps.exif_transpose(opened).convert('RGB');rgb.load()
        if det=='npr':w,hh=rgb.size;rgb=rgb.crop((0,0,w-w%2,hh-hh%2))
        t=tf(rgb);assert t.dtype==torch.float32 and torch.isfinite(t).all();return t
    def native(tensors,description):
        nonlocal forward_count
        outputs=[];limit=(1 if tensors[0].shape[-1]*tensors[0].shape[-2]>1024**2 else 4) if det=='npr' else 8
        for off in range(0,len(tensors),limit):
            tt=tensors[off:off+limit];capture.clear()
            with (out/'forward_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(description=description,count=len(tt),time=time.time()))+'\n')
            forward_count+=len(tt)
            with torch.inference_mode():
                xx=torch.stack(tt).to('cuda:0')
                if det=='dda':hh,zz=model(xx,return_feature=True)
                else:
                    original=model(xx);zz=original[0] if isinstance(original,tuple) else original
                    assert len(capture)==1;hh=capture[0]
                assert hh.shape==(len(tt),DETS[det]) and zz.shape==(len(tt),1)
                assert torch.isfinite(hh).all() and torch.isfinite(zz).all()
                assert torch.equal(head(hh),zz),'native full-head replay failed'
                outputs.extend(zip(hh.cpu().numpy(),zz.flatten().cpu().numpy()))
        return outputs
    for i,r in enumerate(rows):
        if i in done:continue
        cached_views=[];pending=[];tensors=[];rrproof=[]
        try:
            for j,q in enumerate(QUALITIES):
                im=images[(r['id'],q)]
                if im['success']!='True':raise RuntimeError(im['error'])
                p=im['path'];assert sha(p)==im['sha256'],'image hash changed';t=tensor(p)
                if q in [0,80]:
                    branch='x' if q==0 else 'J80'
                    if r['split']=='development':
                        old=oldmap[(r['historical_id'],branch)];oldpath=old['path'];idx=int(old['feature_index'])
                        hh=np.array(oldh[idx],copy=True);zz=float(old.get('extracted_logit') or old['logit'])
                        assert hashlib.sha256(t.numpy().tobytes()).hexdigest()==old['tensor_sha256'],'historical tensor mismatch'
                    else:
                        oldpath=A01/'references'/branch/r['analysis_pixel_sha256'][:2]/(r['analysis_pixel_sha256']+('.png' if q==0 else '.jpg'))
                        idx=int(r['a01_index']);b=0 if q==0 else 1;hh=np.array(ah[idx,b],copy=True);zz=float(az[idx,b])
                    other=tensor(oldpath);assert torch.equal(t,other),'cache input not exactly equal'
                    cached_views.append((j,hh,zz));rrproof.append(dict(id=r['id'],q=q,source=str(oldpath),input_tensor_bytes_equal=True,tensor_sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest()))
                    # Each split has one two-view native smoke; these extra forwards are included in budget.
                    if r['split'] not in smoke_splits:
                        observed=native([t],dict(id=r['id'],q=q,phase='cache_replay_smoke'))[0]
                        assert np.allclose(observed[0],hh,atol=1e-4,rtol=1e-5),'historical feature replay mismatch'
                        assert np.isclose(observed[1],zz,atol=1e-4,rtol=1e-5),'historical logit replay mismatch'
                else:pending.append(j);tensors.append(t)
            outputs=native(tensors,dict(id=r['id'],phase='new_quality_forward'))
            for j,hh,zz in cached_views:h[i,j]=hh;z[i,j]=zz
            for j,(hh,zz) in zip(pending,outputs):h[i,j]=hh;z[i,j]=zz
            assert np.isfinite(h[i]).all() and np.isfinite(z[i]).all()
            smoke_splits.add(r['split']);proof+=rrproof;reused+=len(cached_views)
            entry=dict(row_index=i,id=r['id'],success=True,cache_sha256=hashlib.sha256(h[i].tobytes()+z[i].tobytes()).hexdigest())
        except Exception as e:
            if isinstance(e,AssertionError):raise
            h[i]=np.nan;z[i]=np.nan;torch.cuda.empty_cache()
            entry=dict(row_index=i,id=r['id'],success=False,error=type(e).__name__+': '+str(e));failures.append(entry)
        h.flush();z.flush()
        with journal.open('a') as f:f.write(json.dumps(entry)+'\n')
        if i%50==0:
            dump(out/'progress.json',dict(detector=det,images_done=i+1,total=len(rows),new_forwards_process=forward_count,cache_views_reused_process=reused,seconds=time.time()-start));print('EXTRACT',det,i+1,len(rows),flush=True)
    hook.remove();writecsv(out/'cache_reuse_proof.csv',proof);writecsv(out/'failures.csv',failures,['row_index','id','success','error'])
    calls=sum(json.loads(s)['count'] for s in (out/'forward_ledger.jsonl').open())
    assert calls<=len(rows)*6,'forward budget exceeded'
    np.save(out/'valid.npy',np.isfinite(z).all(1)&np.isfinite(h).all((1,2)))
    dump(out/'completion.json',dict(status='COMPLETE',rows=len(rows),valid=int(np.isfinite(z).all(1).sum()),native_forwards=calls,max_forward_budget=len(rows)*6,seconds=time.time()-start,features_sha256=sha(hp),logits_sha256=sha(zp),cache_reuse_proof_sha256=sha(out/'cache_reuse_proof.csv')))
    print('DETECTOR_COMPLETE',det,flush=True)
if __name__=='__main__':main()
