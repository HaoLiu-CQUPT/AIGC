from r05_common import *
import io,collections
import numpy as np
from PIL import Image,ImageOps
class Images:
    def __init__(self,rs,det,tf):self.rs,self.det,self.tf=rs,det,tf
    def __len__(self):return len(self.rs)
    def __getitem__(self,i):
        r=self.rs[i]
        try:
            assert r.get('reference_ok'),'reference_failed'
            assert sha(r['source_path'])==r['file_sha256']
            with Image.open(r['source_path']) as im:
                native=im.convert('RGB');native.load();rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            l,t=r['crop_left'],r['crop_top'];x=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']))
            assert pixel_hash(x)==r['aligned_pixel_sha256']
            b=io.BytesIO();x.save(b,'JPEG',quality=80,subsampling=2,optimize=False,progressive=False);b.seek(0)
            with Image.open(b) as im:j=im.convert('RGB');j.load()
            assert sha(r['R21_path'])==r['R21_sha256']
            with Image.open(r['R21_path']) as im:v=im.convert('RGB');v.load()
            tensors=[]
            for im in [x,j,v,rgb if self.det=='dda' else native]:
                if self.det=='npr':w,h=im.size;im=im.crop((0,0,w-w%2,h-h%2))
                tensors.append(self.tf(im))
            return r['index'],tensors,''
        except Exception as e:return r['index'],[],type(e).__name__+': '+str(e)
def collate(batch):return batch
def main():
    import torch
    from torch.utils.data import DataLoader
    check_lock();det=sys.argv[1];start=time.time();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    sys.path.insert(0,str(A01/'scripts'));from detectors import load_detector
    device='cuda:0';model,head,tf,ckpt,historical=load_detector(det,device)
    rr=rows(ROOT/'data_manifest.jsonl');n=len(rr);d=CONFIG['detectors'][det];out=ROOT/'features'/det;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():return
    contract=dict(detector=det,dimension=d,checkpoint=str(ckpt),checkpoint_sha256=sha(ckpt),loaded_state_exact_historical=True,historical_contract_sha256=sha(historical/'feature_contract.json'),transform=str(tf),dtype='float32',TF32=False,frozen=True,branches=['x','J80','R21'],raw_branches=['x','J80','R21','full'],data_manifest_sha256=sha(ROOT/'data_manifest.jsonl'),torch=torch.__version__)
    dump(out/'contract.json',contract)
    existing=(out/'features.npy').exists()
    h=np.lib.format.open_memmap(out/'features.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,3,d))
    z=np.lib.format.open_memmap(out/'raw_logits.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,4))
    if not existing:h[:]=np.nan;z[:]=np.nan;h.flush();z.flush()
    cap=[];hook=head.register_forward_pre_hook(lambda m,args:cap.append(args[0]));calls=0;failed=[]
    for off in range(0,n,SHARD):
        marker=out/f'shard_{off//SHARD:05d}.json'
        if marker.exists():
            meta=json.loads(marker.read_text());assert hashlib.sha256(h[off:off+SHARD].tobytes()).hexdigest()==meta['h_sha256'];assert hashlib.sha256(z[off:off+SHARD].tobytes()).hexdigest()==meta['z_sha256'];continue
        ref=ROOT/'reference_shards'/f'{off//SHARD:05d}.jsonl'
        while not ref.exists():
            if (ROOT/'pipeline_failure.json').exists():raise RuntimeError('Upstream pipeline failed')
            time.sleep(3)
        group=rows(ref);assert [r['index'] for r in group]==list(range(off,off+len(group)))
        loader=DataLoader(Images(group,det,tf),batch_size=8,num_workers=4,collate_fn=collate,prefetch_factor=2)
        for batch in loader:
            shapes=collections.defaultdict(list)
            for i,tensors,error in batch:
                if error:failed.append(dict(index=i,error=error));continue
                for b,ten in enumerate(tensors):shapes[tuple(ten.shape)].append((i,b,ten))
            for items in shapes.values():
                limit=4 if det=='npr' else 16
                for begin in range(0,len(items),limit):
                    entries=items[begin:begin+limit];xx=torch.stack([q[2] for q in entries]).to(device);cap.clear()
                    try:
                        with torch.inference_mode():
                            ans=model(xx);zz=ans[0] if isinstance(ans,tuple) else ans
                            assert len(cap)==1;hh=cap[0];assert hh.shape==(len(entries),d) and zz.shape==(len(entries),1)
                            assert torch.equal(head(hh),zz),'complete head replay mismatch'
                            assert torch.isfinite(hh).all() and torch.isfinite(zz).all()
                        a=hh.cpu().numpy();b=zz.flatten().cpu().numpy();calls+=len(entries)
                        for (i,slot,_),value,score in zip(entries,a,b):
                            if slot<3:h[i,slot]=value
                            z[i,slot]=score
                    except AssertionError:raise
                    except Exception as e:
                        for i,b,_ in entries:failed.append(dict(index=i,branch=b,error=type(e).__name__+': '+str(e)))
                        torch.cuda.empty_cache()
        h.flush();z.flush();write_rows(out/f'failures_{off//SHARD:05d}.jsonl',failed);failed=[]
        dump(marker,dict(start=off,end=off+len(group),h_sha256=hashlib.sha256(h[off:off+len(group)].tobytes()).hexdigest(),z_sha256=hashlib.sha256(z[off:off+len(group)].tobytes()).hexdigest()))
        dump(out/'progress.json',dict(completed=off+len(group),total=n,seconds=time.time()-start,native_forwards_this_process=calls))
        print('FEATURES',det,off+len(group),n,round(time.time()-start,1),flush=True)
    hook.remove();valid=np.isfinite(h).all((1,2))&np.isfinite(z).all(1);np.save(out/'valid.npy',valid)
    dump(out/'summary.json',dict(status='COMPLETE',total=n,valid=int(valid.sum()),failed=int((~valid).sum()),feature_array_sha256=sha(out/'features.npy'),raw_array_sha256=sha(out/'raw_logits.npy'),contract_sha256=sha(out/'contract.json'),seconds=time.time()-start,native_forwards_this_process=calls))
if __name__=='__main__':main()
