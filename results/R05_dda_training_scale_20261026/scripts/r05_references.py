from r05_common import *
import io,concurrent.futures,shutil
import numpy as np
from PIL import Image,ImageOps
def read_image(r):
    assert sha(r['source_path'])==r['file_sha256']
    with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
    l,t=r['crop_left'],r['crop_top'];im=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']))
    assert pixel_hash(im)==r['aligned_pixel_sha256']
    return np.asarray(im).copy()
class Images:
    def __init__(self,rs):self.rs=rs
    def __len__(self):return len(self.rs)
    def __getitem__(self,i):
        try:return i,read_image(self.rs[i]),''
        except Exception as e:return i,None,type(e).__name__+': '+str(e)
def save(r,arr,seconds):
    r=dict(r);p=ROOT/'references/R21'/r['base_id'][-2:]/(r['id']+'.png');p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp');im=Image.fromarray(arr,'RGB');im.save(q,'PNG');q.replace(p)
    r.update(reference_ok=True,R21_path=str(p),R21_sha256=sha(p),R21_pixel_sha256=pixel_hash(im),vae_seconds=seconds)
    return r
def main():
    import torch
    from diffusers import AutoencoderKL
    from torch.utils.data import DataLoader
    check_lock();start=time.time();rr=rows(ROOT/'data_manifest.jsonl');n=len(rr);torch.set_num_threads(4)
    worker=int(sys.argv[1]);workers=int(sys.argv[2])
    device='cuda:0';torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    vaep=Path(CONFIG['vae_source'])
    assert sha(vaep/'config.json')=='d69281aa3f6a0f3c41aaf6778e35464fc6ee8a92e6ac8a8b1eb679f6df6423eb'
    assert sha(vaep/'diffusion_pytorch_model.safetensors')=='a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815'
    vae=AutoencoderKL.from_pretrained(vaep,torch_dtype=torch.float16,local_files_only=True,use_safetensors=True).to(device).eval()
    for p in vae.parameters():p.requires_grad_(False)
    failed=0;made=0
    for off in range(0,n,SHARD):
        if (off//SHARD)%workers!=worker:continue
        assert shutil.disk_usage(ROOT).free>80*1024**3,'Less than 80 GiB free; stop before exhausting shared disk'
        target=ROOT/'reference_shards'/f'{off//SHARD:05d}.jsonl';group=rr[off:off+SHARD]
        if target.exists():
            saved=rows(target);assert [r['id'] for r in saved]==[r['id'] for r in group]
            for r in saved:
                if r.get('reference_ok'):assert sha(r['R21_path'])==r['R21_sha256']
            failed+=sum(not r.get('reference_ok') for r in saved);continue
        output={};loader=DataLoader(Images(group),batch_size=None,num_workers=4,prefetch_factor=2)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            pending=[]
            for i,arr,error in loader:
                r=group[i];t=time.perf_counter()
                try:
                    if error:raise RuntimeError(error)
                    x=arr.to(device,dtype=torch.float16).permute(2,0,1)[None]/255*2-1
                    with torch.inference_mode():
                        lat=vae.encode(x).latent_dist.sample(generator=torch.Generator(device=device).manual_seed(r['vae_seed']));scale=vae.config.scaling_factor;lat=lat*scale
                        y=vae.decode(lat/scale).sample;assert torch.isfinite(y).all()
                        a=((y.float().clamp(-1,1)+1)/2*255)[0].permute(1,2,0).cpu().numpy().clip(0,255).astype(np.uint8)
                    pending.append(pool.submit(save,r,a,time.perf_counter()-t));made+=1
                    if len(pending)>=16:
                        value=pending.pop(0).result();output[value['id']]=value
                except Exception as e:
                    output[r['id']]={**r,'reference_ok':False,'failure':type(e).__name__+': '+str(e)};failed+=1;torch.cuda.empty_cache()
            for f in pending:
                value=f.result();output[value['id']]=value
        assert len(output)==len(group)
        write_rows(target,[output[r['id']] for r in group])
        dump(ROOT/f'reference_progress_{worker}.json',dict(last_row=off+len(group),total=n,failed=failed,seconds=time.time()-start,created_this_process=made,worker=worker,workers=workers))
        print('REFERENCES',off+len(group),n,'failed',failed,round(time.time()-start,1),flush=True)
    dump(ROOT/f'reference_summary_{worker}.json',dict(status='COMPLETE',total=n,failed=failed,created_this_process=made,seconds=time.time()-start,worker=worker,workers=workers,vae_config_sha256=sha(vaep/'config.json'),vae_weight_sha256=sha(vaep/'diffusion_pytorch_model.safetensors')))
if __name__=='__main__':main()
