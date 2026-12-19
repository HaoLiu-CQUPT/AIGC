from j03_common import *
import io,collections
import numpy as np
from PIL import Image,ImageOps,features
class Images:
 def __init__(self,rs,tf):self.rs,self.tf=rs,tf
 def __len__(self):return len(self.rs)
 def __getitem__(self,i):
  r=self.rs[i]
  try:
   assert sha(r['source_path'])==r['file_sha256']
   with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
   l,t=r['crop_left'],r['crop_top'];x=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']))
   assert pix(x)==r['aligned_pixel_sha256']
   qq=[95,90,60,40]+([0,80] if i<64 else [])
   tensors=[]
   for q in qq:
    if q==0:im=x
    else:
     b=io.BytesIO();x.save(b,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False);b.seek(0)
     with Image.open(b) as j:im=j.convert('RGB');im.load()
    tensors.append((q,self.tf(im)))
   return i,tensors,''
  except (OSError,ValueError) as e:return i,[],type(e).__name__+': '+str(e)
def collate(b):return b
def main():
 checklock();det=sys.argv[1];os.environ['CUDA_VISIBLE_DEVICES']=CFG['gpu_map'][det]
 import torch
 from torch.utils.data import DataLoader
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 out=ROOT/'logits'/det;out.mkdir(parents=True,exist_ok=True)
 if (out/'completion.json').exists():return
 sys.path.insert(0,str(A01/'scripts'));from detectors import load_detector
 start=time.time();model,head,tf,ckpt,_=load_detector(det,'cuda:0')
 old=json.loads((R05/'features'/det/'contract.json').read_text());assert old['transform']==str(tf) and old['checkpoint_sha256']==sha(ckpt)
 assert all(not p.requires_grad for p in model.parameters())
 rr=rows(ROOT/'data_manifest.jsonl');ix=[r['R05_index'] for r in rr];raw=np.load(R05/'features'/det/'raw_logits.npy',mmap_mode='r')[ix]
 z=np.full((len(rr),6),np.nan,np.float32);z[:,0]=raw[:,0];z[:,3]=raw[:,1];full=raw[:,3].copy()
 calls=0;errors=[];replay=[];cap=[];hook=head.register_forward_pre_hook(lambda m,args:cap.append(args[0]))
 # Shards permit safe resume without overwriting completed work.
 for off in range(0,len(rr),512):
  marker=out/f'shard_{off//512:04d}.npz'
  if marker.exists():
   a=np.load(marker);z[off:off+len(a['z'])]=a['z'];calls+=int(a['calls']);replay.extend(a['replay'].tolist());continue
  shard=rr[off:off+512];ds=Images(shard,tf)
  # __getitem__ uses shard-relative indices; replay first64 of every shard also verifies cache consistency.
  loader=DataLoader(ds,batch_size=16,num_workers=4,collate_fn=collate)
  before=calls;rep=[]
  for batch in loader:
   items=[]
   for local,tt,error in batch:
    i=off+local
    if error:errors.append(dict(index=i,id=rr[i]['id'],error=error));z[i]=np.nan;continue
    items.extend((i,q,t) for q,t in tt)
   limit=16 if det=='dda' else 64
   for begin in range(0,len(items),limit):
    ent=items[begin:begin+limit];xx=torch.stack([t for _,_,t in ent]).to('cuda:0');cap.clear()
    with torch.inference_mode():
     ans=model(xx);zz=ans[0] if isinstance(ans,tuple) else ans
     assert len(cap)==1 and torch.equal(head(cap[0]),zz) and torch.isfinite(zz).all()
    vals=zz.flatten().cpu().numpy();calls+=len(ent)
    for (i,q,_),value in zip(ent,vals):
     col=CFG['qualities'].index(q)
     if q in [0,80]:
      diff=float(abs(float(value)-float(z[i,col])));rep.append(diff)
      assert np.isclose(value,z[i,col],atol=2e-4,rtol=2e-5),(det,i,q,value,z[i,col])
     else:z[i,col]=value
  replay.extend(rep);np.savez_compressed(marker,z=z[off:off+len(shard)],calls=calls-before,replay=np.array(rep))
  np.save(out/'logits.npy',z);np.save(out/'full.npy',full)
  dump(out/'progress.json',dict(detector=det,done=off+len(shard),total=len(rr),forwards=calls,seconds=time.time()-start,failures=len(errors)))
  print('EXTRACT',det,off+len(shard),len(rr),round(time.time()-start,1),flush=True)
 hook.remove();np.save(out/'logits.npy',z);np.save(out/'full.npy',full);writecsv(out/'failures.csv',errors)
 dump(out/'completion.json',dict(status='COMPLETE',detector=det,N=len(rr),valid=int(np.isfinite(z).all(1).sum()),failures=len(errors),new_forwards=calls,cache_replay_count=len(replay),cache_replay_max_abs_difference=max(replay),seconds=time.time()-start,checkpoint_sha256=sha(ckpt),transform=str(tf),frozen=True,logits_sha256=sha(out/'logits.npy'),full_sha256=sha(out/'full.npy'),jpeg_library=features.version('jpg'),cache_reuse='R05 original/Q80/full; shard-first64 original/Q80 replay'))
 print('EXTRACTION_COMPLETE',det,flush=True)
if __name__=='__main__':main()
