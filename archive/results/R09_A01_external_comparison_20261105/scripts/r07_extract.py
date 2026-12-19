from r07_common import *
import io,collections
import numpy as np
from PIL import Image,ImageOps,features,__version__ as pillow_version

class Images:
    def __init__(self,rs,tf,det):self.rs,self.tf,self.det=rs,tf,det
    def __len__(self):return len(self.rs)
    def __getitem__(self,index):
        r=self.rs[index]
        try:
            assert sha(r['source_path'])==r['file_sha256'],'source file changed'
            with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            l,t=r['crop_left'],r['crop_top'];x=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']))
            assert hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()==r['aligned_pixel_sha256'],'crop changed'
            qs=[q for q in CFG['qualities'] if q!=80]+([0,80] if index<4 else [])
            tensors=[]
            for q in qs:
                if q==0:view=x
                else:
                    b=io.BytesIO();x.save(b,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False);b.seek(0)
                    with Image.open(b) as im:view=im.convert('RGB');view.load()
                tensors.append((q,self.tf(view.crop((0,0,view.width-view.width%2,view.height-view.height%2)) if self.tf is not None and getattr(self,'det',None)=='npr' else view)))
            return index,tensors,''
        except (OSError,ValueError) as error:return index,[],type(error).__name__+': '+str(error)
def collate(batch):return batch

def main():
    lock();det=sys.argv[1]
    import torch
    from torch.utils.data import DataLoader
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    sys.path.insert(0,str(A01/'scripts'));from detectors import load_detector
    out=ROOT/('smoke' if '--smoke' in sys.argv else 'features')/det;out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():return
    rr=rows(ROOT/'data_manifest.jsonl');assert sha(ROOT/'data_manifest.jsonl')==json.loads((ROOT/'sample_lock.json').read_text())['manifest_sha256']
    if '--smoke' in sys.argv:rr=[rr[i] for i in np.linspace(0,len(rr)-1,CFG['smoke_images'],dtype=int)]
    n=len(rr);d=CFG['detectors'][det];model,head,tf,ckpt,_=load_detector(det,'cuda:0');old=json.loads((SOURCE/'features'/det/'contract.json').read_text())
    assert old['checkpoint_sha256']==sha(ckpt) and old['transform']==str(tf);assert all(not p.requires_grad for p in model.parameters());model.eval()
    original=np.load(SOURCE/'features'/det/'features.npy',mmap_mode='r');raw=np.load(SOURCE/'features'/det/'raw_logits.npy',mmap_mode='r');baseix=np.array([r['R05_index' if CFG.get('training_stage') else 'source_index'] for r in rr]);q80=1+CFG['qualities'].index(80)
    historical_inputs={}
    if det=='dda':
        wanted={int(baseix[i])*4+b for i in range(n) if i%256<4 for b in [0,1]}
        for line in (SOURCE/'features'/det/'input_manifest.jsonl').open():
            entry=json.loads(line)
            if entry['position'] in wanted:historical_inputs[entry['position']]=entry['tensor_sha256']
            if len(historical_inputs)==len(wanted):break
        assert set(historical_inputs)==wanted,'historical input tensor identities incomplete'
    dump(out/'contract.json',dict(detector=det,dimension=d,checkpoint_sha256=sha(ckpt),transform=str(tf),frozen=True,head_replay=True,branches=['x',*['J'+str(q) for q in CFG['qualities']],'R21'],source_contract_sha256=sha(SOURCE/'features'/det/'contract.json'),jpeg=CFG['jpeg'],Pillow=pillow_version,libjpeg=features.version('jpg'),torch=torch.__version__,dtype='float32',TF32=False))
    exists=(out/'features.npy').exists();h=np.lib.format.open_memmap(out/'features.npy',mode='r+' if exists else 'w+',dtype='float32',shape=(n,len(CFG['qualities'])+2,d));z=np.lib.format.open_memmap(out/'logits.npy',mode='r+' if exists else 'w+',dtype='float32',shape=(n,len(CFG['qualities'])+2))
    if not exists:
        h[:]=np.nan;z[:]=np.nan
        for off in range(0,n,2048):
            ii=baseix[off:off+2048];h[off:off+len(ii),0]=original[ii,0];h[off:off+len(ii),q80]=original[ii,1];h[off:off+len(ii),-1]=original[ii,2];z[off:off+len(ii),0]=raw[ii,0];z[off:off+len(ii),q80]=raw[ii,1];z[off:off+len(ii),-1]=raw[ii,2]
        h.flush();z.flush()
    captured=[];hook=head.register_forward_pre_hook(lambda module,args:captured.append(args[0]));start=time.time();calls=0;failed=[];replays=[]
    for off in range(0,n,256):
        shard=rr[off:off+256];marker=out/f'shard_{off//256:04d}.json'
        if marker.exists():
            m=json.loads(marker.read_text());assert hashlib.sha256(h[off:off+len(shard)].tobytes()).hexdigest()==m['h_sha256'];assert hashlib.sha256(z[off:off+len(shard)].tobytes()).hexdigest()==m['z_sha256'];calls+=m['forwards'];failed+=m['failures'];replays+=m['replay'];continue
        before=calls;errors=[];rep=[]
        loader=DataLoader(Images(shard,tf,det),batch_size=8,num_workers=0,collate_fn=collate)
        for batch in loader:
            items=[]
            for i,views,error in batch:
                if error:errors.append(dict(index=off+i,id=rr[off+i]['id'],error=error));h[off+i]=np.nan;z[off+i]=np.nan;continue
                items.extend((off+i,q,tensor) for q,tensor in views)
            buckets=collections.defaultdict(list)
            for item in items:buckets[tuple(item[2].shape)].append(item)
            packed=[];limit=4 if det=='npr' else 16
            for bucket in buckets.values():
                packed.extend(bucket[i:i+limit] for i in range(0,len(bucket),limit))
            for entries in packed:
                captured.clear();inp=torch.stack([tensor for _,_,tensor in entries]).to('cuda:0')
                with torch.inference_mode():
                    answer=model(inp);scores=answer[0] if isinstance(answer,tuple) else answer
                    assert len(captured)==1 and captured[0].shape==(len(entries),d) and torch.equal(head(captured[0]),scores)
                    assert torch.isfinite(captured[0]).all() and torch.isfinite(scores).all()
                hh=captured[0].cpu().numpy();zz=scores.flatten().cpu().numpy();calls+=len(entries)
                for (i,q,input_tensor),value,score in zip(entries,hh,zz):
                    slot=0 if q==0 else 1+CFG['qualities'].index(q)
                    if q in [0,80]:
                        diff=float(np.max(np.abs(value-h[i,slot])));zdiff=float(abs(float(score)-float(z[i,slot])));rep.append(dict(index=i,q=q,feature_max_abs=diff,logit_abs=zdiff))
                        if det=='dda':
                            # A01 caches contain multiple native batch shapes. The original
                            # interrupted sample replays exactly in its historical batch;
                            # cross-batch FP32 outputs differ despite identical input bytes.
                            # Keep fresh x/J80 differences as diagnostics and verify actual
                            # cache identity plus its original head, rather than widening a
                            # numerical tolerance or changing any reused feature/logit.
                            pos=int(baseix[i])*4+(0 if q==0 else 1)
                            assert hashlib.sha256(input_tensor.numpy().tobytes()).hexdigest()==historical_inputs[pos],('cached input changed',i,q)
                            with torch.inference_mode():cached_head=float(head(torch.from_numpy(np.array(h[i,slot],copy=True)).reshape(1,-1).to('cuda:0')).item())
                            assert np.isclose(cached_head,z[i,slot],atol=2e-4,rtol=2e-5),('cached original head changed',i,q)
                            rep[-1].update(input_tensor_sha256_equal=True,cached_head_abs=float(abs(cached_head-float(z[i,slot]))),policy='exact historical input identity and original-head replay; fresh cross-batch differences diagnostic')
                        else:
                            assert np.allclose(value,h[i,slot],atol=2e-4,rtol=2e-5) and np.isclose(score,z[i,slot],atol=2e-4,rtol=2e-5),(det,i,q,diff,zdiff)
                    else:h[i,slot]=value;z[i,slot]=score
        h.flush();z.flush();dump(marker,dict(start=off,end=off+len(shard),h_sha256=hashlib.sha256(h[off:off+len(shard)].tobytes()).hexdigest(),z_sha256=hashlib.sha256(z[off:off+len(shard)].tobytes()).hexdigest(),forwards=calls-before,failures=errors,replay=rep))
        failed+=errors;replays+=rep
        dump(out/'progress.json',dict(detector=det,done=off+len(shard),total=n,new_forwards=calls,failures=len(failed),seconds=time.time()-start))
        print('FEATURES',det,off+len(shard),n,'seconds',round(time.time()-start,1),flush=True)
    hook.remove();valid=np.isfinite(h).all((1,2))&np.isfinite(z).all(1);np.save(out/'valid.npy',valid)
    dump(out/'completion.json',dict(status='COMPLETE',N=n,valid=int(valid.sum()),failures=failed,replay_count=len(replays),replay_max_feature_abs=max(r['feature_max_abs'] for r in replays),replay_max_logit_abs=max(r['logit_abs'] for r in replays),new_forwards=calls,seconds=time.time()-start,features_sha256=sha(out/'features.npy'),logits_sha256=sha(out/'logits.npy'),contract_sha256=sha(out/'contract.json')))
if __name__=='__main__':main()
