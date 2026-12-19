from r07_common import *
import io
import numpy as np
from PIL import Image,ImageOps,features,__version__ as pillow_version

class Images:
    def __init__(self,rs,tf):self.rs,self.tf=rs,tf
    def __len__(self):return len(self.rs)
    def __getitem__(self,i):
        r=self.rs[i]
        try:
            assert sha(r['source_path'])==r['file_sha256'],'source changed'
            with Image.open(r['source_path']) as im:
                native=im.convert('RGB');native.load();rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            l,t=r['crop_left'],r['crop_top'];x=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']))
            assert hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()==r['aligned_pixel_sha256'],'aligned crop changed'
            assert sha(r['R21_path'])==r['R21_sha256'],'R21 changed'
            with Image.open(r['R21_path']) as im:v=im.convert('RGB');v.load()
            views=[x]
            for q in CFG['qualities']:
                b=io.BytesIO();x.save(b,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False);b.seek(0)
                with Image.open(b) as im:j=im.convert('RGB');j.load()
                views.append(j)
            views.extend([v,native]);return i,[self.tf(v) for v in views],''
        except (OSError,ValueError) as e:return i,[],repr(e)

def collate(batch):return batch
def main():
    lock();det,scope=sys.argv[1:3];smoke='--smoke' in sys.argv
    import torch
    from torch.utils.data import DataLoader
    from r08_detectors import Adapter
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if scope=='external':
        freeze=json.loads((ROOT/'development_freeze.json').read_text())
        for f,digest in freeze['files'].items():assert sha(ROOT/f)==digest,f
    folder=ROOT/('smoke' if smoke else scope+'_features')/det;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'completion.json').exists():return
    manifest=ROOT/(scope+'_manifest.jsonl');rr=rows(manifest);assert sha(manifest)==json.loads((ROOT/'sample_lock.json').read_text())[scope+'_manifest_sha256']
    if smoke:
        # Both labels, fixed development rows, no metric used to choose implementation.
        rr=[r for y in [0,1] for r in [r for r in rr if r['label']==y][:4]]
    model=Adapter(det,'cuda:0');n=len(rr);d=CFG['detectors'][det];start=time.time()
    dump(folder/'contract.json',dict(model.contract,manifest_sha256=sha(manifest),jpeg=CFG['jpeg'],qualities=CFG['qualities'],Pillow=pillow_version,libjpeg=features.version('jpg'),torch=torch.__version__))
    existing=(folder/'features.npy').exists()
    h=np.lib.format.open_memmap(folder/'features.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,14,d))
    z=np.lib.format.open_memmap(folder/'logits.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,15))
    if not existing:h[:]=np.nan;z[:]=np.nan;h.flush();z.flush()
    failures=[];replays=[];calls=0
    for off in range(0,n,CFG['shard_size']):
        shard=rr[off:off+CFG['shard_size']];mark=folder/f'shard_{off//CFG["shard_size"]:05d}.json'
        if mark.exists():
            m=json.loads(mark.read_text());assert hashlib.sha256(h[off:off+len(shard)].tobytes()).hexdigest()==m['h_sha256'];assert hashlib.sha256(z[off:off+len(shard)].tobytes()).hexdigest()==m['z_sha256'];failures+=m['failures'];continue
        loader=DataLoader(Images(shard,model.tf),batch_size=8,num_workers=4,collate_fn=collate);errors=[]
        for batch in loader:
            entries=[]
            for i,views,error in batch:
                if error:errors.append(dict(index=off+i,id=shard[i]['id'],error=error));continue
                entries.extend((off+i,b,tensor) for b,tensor in enumerate(views))
            limit=CFG['inference_batch'][det]
            for begin in range(0,len(entries),limit):
                part=entries[begin:begin+limit];inp=torch.stack([t for _,_,t in part]).to('cuda:0')
                with torch.inference_mode():
                    score,feature=model.forward(inp)
                    if not replays:
                        old_score=score.clone();old_feature=feature.clone();direct=model.model(inp)
                        direct_score=direct[:,1]-direct[:,0] if det=='fatformer' else direct.flatten()
                        assert torch.equal(direct_score,old_score)
                        halves=[model.forward(t) for t in inp.split(max(1,len(inp)//2))];s2=torch.cat([v[0] for v in halves]);h2=torch.cat([v[1] for v in halves])
                        diff=float((s2-old_score).abs().max());hdiff=float((h2-old_feature).abs().max())
                        assert torch.allclose(s2,old_score,atol=5e-4,rtol=2e-5) and torch.allclose(h2,old_feature,atol=5e-4,rtol=2e-5),(diff,hdiff)
                        replays.append(dict(score_max_abs=diff,feature_max_abs=hdiff,batch=len(inp),direct_original_equal=True))
                hh=feature.cpu().numpy();ss=score.cpu().numpy();calls+=len(part)
                for (i,b,_),value,scorevalue in zip(part,hh,ss):
                    if b<14:h[i,b]=value
                    z[i,b]=scorevalue
        h.flush();z.flush();failures+=errors
        dump(mark,dict(start=off,end=off+len(shard),h_sha256=hashlib.sha256(h[off:off+len(shard)].tobytes()).hexdigest(),z_sha256=hashlib.sha256(z[off:off+len(shard)].tobytes()).hexdigest(),failures=errors))
        dump(folder/'progress.json',dict(detector=det,scope=scope,done=off+len(shard),total=n,failures=len(failures),native_forwards=calls,seconds=time.time()-start,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        print('FEATURES',det,scope,off+len(shard),n,'failed',len(failures),'seconds',round(time.time()-start,1),flush=True)
    model.assert_unchanged();valid=np.isfinite(h).all((1,2))&np.isfinite(z).all(1);np.save(folder/'valid.npy',valid)
    dump(folder/'completion.json',dict(status='COMPLETE',N=n,valid=int(valid.sum()),failures=failures,replays=replays,seconds=time.time()-start,features_sha256=sha(folder/'features.npy'),logits_sha256=sha(folder/'logits.npy'),contract_sha256=sha(folder/'contract.json'),model_unchanged=True))
    if smoke:assert valid.all(),failures
if __name__=='__main__':main()
