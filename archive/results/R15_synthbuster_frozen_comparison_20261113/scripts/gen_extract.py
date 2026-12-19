from r07_common import *
import io,collections
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageOps,features,__version__ as pillow_version

def pixel(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

class Images:
    def __init__(self,rs,adapter):self.rs,self.adapter=rs,adapter
    def __len__(self):return len(self.rs)
    def __getitem__(self,i):
        r=self.rs[i]
        try:
            assert sha(r['source_path'])==r['file_sha256']
            with Image.open(r['source_path']) as im:native=im.convert('RGB');native.load();rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            l,t=r['crop_left'],r['crop_top'];x=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']));assert pixel(x)==r['aligned_pixel_sha256']
            views=[x]
            for q in CFG['qualities']:
                b=io.BytesIO();x.save(b,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False);b.seek(0)
                with Image.open(b) as im:j=im.convert('RGB');j.load()
                views.append(j)
            assert sha(r['R21_path'])==r['R21_sha256']
            with Image.open(r['R21_path']) as im:v=im.convert('RGB');v.load()
            views.extend([v,rgb if self.adapter.det=='dda' else native]);result=[]
            for view in views:
                if self.adapter.det=='npr':view=view.crop((0,0,view.width-view.width%2,view.height-view.height%2))
                result.append(self.adapter.tf(view))
            return i,result,''
        except (OSError,ValueError) as e:return i,[],repr(e)

def main():
    lock();det=sys.argv[1];smoke='--smoke' in sys.argv
    import torch

    from gen_adapter import Adapter
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    freeze=json.loads((ROOT/'model_freeze.json').read_text());assert freeze['status']=='FROZEN' and sha(ROOT/'selected_checkpoint_catalog.json')==freeze['catalog_sha256']
    for r in json.loads((ROOT/'selected_checkpoint_catalog.json').read_text()):assert sha(r['checkpoint'])==r['model_sha256'] and sha(r['scaler'])==r['scaler_sha256']
    out=ROOT/('smoke' if smoke else 'features')/det;out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():return
    rr=rows(ROOT/'inference_manifest.jsonl');assert sha(ROOT/'inference_manifest.jsonl')==json.loads((ROOT/'reference_lock.json').read_text())['inference_manifest_sha256']
    if smoke:rr=[next(r for r in rr if r['generator']==g) for g in sorted({r['generator'] for r in rr})]
    adapter=Adapter(det);n=len(rr);d=CFG['detectors'][det];start=time.time();dump(out/'contract.json',dict(adapter.contract,qualities=CFG['qualities'],jpeg=CFG['jpeg'],Pillow=pillow_version,libjpeg=features.version('jpg'),num_workers=4,worker_type="thread",shape_bucket=True))
    existing=(out/'features.npy').exists();h=np.lib.format.open_memmap(out/'features.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,14,d));z=np.lib.format.open_memmap(out/'logits.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,15))
    if not existing:h[:]=np.nan;z[:]=np.nan;h.flush();z.flush()
    calls=0;failures=[];replay=[]
    with ThreadPoolExecutor(4) as pool:
        for off in range(0,n,CFG['shard_size']):
            part=rr[off:off+CFG['shard_size']];marker=out/f'shard_{off//CFG["shard_size"]:05d}.json'
            if marker.exists():
                m=json.loads(marker.read_text());assert hashlib.sha256(h[off:off+len(part)].tobytes()).hexdigest()==m['h_sha256'];assert hashlib.sha256(z[off:off+len(part)].tobytes()).hexdigest()==m['z_sha256'];failures+=m['failures'];calls+=m['forwards'];continue
            errors=[];before=calls
            images=Images(part,adapter)
            for begin in range(0,len(part),4):
                batch=list(pool.map(images.__getitem__,range(begin,min(begin+4,len(part)))))
                buckets=collections.defaultdict(list)
                for i,views,error in batch:
                    if error:errors.append(dict(index=off+i,id=part[i]['id'],error=error));continue
                    for slot,t in enumerate(views):buckets[tuple(t.shape)].append((off+i,slot,t))
                for entries in buckets.values():
                    limit=CFG['inference_batch'][det]
                    for begin in range(0,len(entries),limit):
                        items=entries[begin:begin+limit];inp=torch.stack([t for _,_,t in items]).to('cuda:0')
                        with torch.inference_mode():
                            score,feature=adapter.forward(inp)
                            if not replay:
                                oldscore=score.clone();oldfeature=feature.clone();halves=[adapter.forward(t) for t in inp.split(max(1,len(inp)//2))];s2=torch.cat([v[0] for v in halves]);h2=torch.cat([v[1] for v in halves]);sd=float((s2-oldscore).abs().max());hd=float((h2-oldfeature).abs().max())
                                assert torch.allclose(s2,oldscore,atol=5e-4,rtol=2e-5) and torch.allclose(h2,oldfeature,atol=5e-4,rtol=2e-5),(det,sd,hd)
                                replay.append(dict(score_max_abs=sd,feature_max_abs=hd,original_head_exact_replay=True))
                        features0=feature.cpu().numpy();scores0=score.cpu().numpy();calls+=len(items)
                        for (i,slot,_),v,s in zip(items,features0,scores0):
                            if slot<14:h[i,slot]=v
                            z[i,slot]=s
            h.flush();z.flush();failures+=errors
            dump(marker,dict(start=off,end=off+len(part),h_sha256=hashlib.sha256(h[off:off+len(part)].tobytes()).hexdigest(),z_sha256=hashlib.sha256(z[off:off+len(part)].tobytes()).hexdigest(),forwards=calls-before,failures=errors))
            dump(out/'progress.json',dict(detector=det,done=off+len(part),total=n,failures=len(failures),forwards=calls,seconds=time.time()-start));print('SYNTHBUSTER_FEATURES',det,off+len(part),n,round(time.time()-start,1),flush=True)
    adapter.assert_unchanged();valid=np.isfinite(h).all((1,2))&np.isfinite(z).all(1);np.save(out/'valid.npy',valid)
    dump(out/'completion.json',dict(status='COMPLETE',N=n,valid=int(valid.sum()),failures=failures,replays=replay,seconds=time.time()-start,forwards=calls,features_sha256=sha(out/'features.npy'),logits_sha256=sha(out/'logits.npy'),contract_sha256=sha(out/'contract.json'),model_unchanged=True))
    if smoke:assert valid.all(),failures
if __name__=='__main__':main()
