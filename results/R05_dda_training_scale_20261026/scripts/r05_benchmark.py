from r05_common import *
import numpy as np
from PIL import Image,ImageOps
def main():
    import torch
    from diffusers import AutoencoderKL
    check_lock();torch.set_num_threads(4);device='cuda:0'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=Path(CONFIG['train_source']);files=sorted((source/'0_real').glob('*.png'))
    # Fixed evenly spread sample; no performance labels or metrics are used.
    sample=[files[i] for i in np.linspace(0,len(files)-1,64,dtype=int)]
    vae=AutoencoderKL.from_pretrained(CONFIG['vae_source'],torch_dtype=torch.float16,local_files_only=True,use_safetensors=True).to(device).eval()
    for p in vae.parameters():p.requires_grad_(False)
    times=[];sizes=[];errors=[]
    for i,p in enumerate(sample):
        try:
            with Image.open(p) as im:im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size;aw,ah=w//8*8,h//8*8;im=im.crop(((w-aw)//2,(h-ah)//2,(w-aw)//2+aw,(h-ah)//2+ah));arr=np.asarray(im).copy()
            torch.cuda.synchronize();t=time.perf_counter()
            x=torch.from_numpy(arr).to(device,dtype=torch.float16).permute(2,0,1)[None]/255*2-1
            with torch.inference_mode():
                lat=vae.encode(x).latent_dist.sample(generator=torch.Generator(device=device).manual_seed(20261026+i));scale=vae.config.scaling_factor;lat=lat*scale
                y=vae.decode(lat/scale).sample
                assert torch.isfinite(y).all()
                out=((y.float().clamp(-1,1)+1)/2*255)[0].permute(1,2,0).cpu().numpy().clip(0,255).astype(np.uint8)
            torch.cuda.synchronize();times.append(time.perf_counter()-t);sizes.append([aw,ah])
        except Exception as e:errors.append(str(e));torch.cuda.empty_cache()
    dump(ROOT/'benchmark.json',dict(status='COMPLETE',sample_count=len(sample),success=len(times),errors=errors,sizes=sizes,vae_seconds_each=times,vae_median_seconds=float(np.median(times)),vae_mean_seconds_after_warmup=float(np.mean(times[3:])),full_236574_vae_GPU_hours=float(np.mean(times[3:])*236574/3600),scope='single-GPU compute and CPU transfer only; excludes audit, PNG encode, detector extraction, training, calibration and external statistics'))
    print((ROOT/'benchmark.json').read_text(),flush=True)
if __name__=='__main__':main()
