from r07_common import *
import shutil
import numpy as np
from PIL import Image,ImageOps

def pixel(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def main():
    lock();worker=int(sys.argv[1]);workers=int(sys.argv[2]);start=time.time();rr=rows(ROOT/'data_manifest.jsonl');assert sha(ROOT/'data_manifest.jsonl')==json.loads((ROOT/'sample_lock.json').read_text())['manifest_sha256']
    cache={}
    # Deterministic first exact aligned pixel match. A01 precedes development.
    for base in [A01,SOURCE,ROOT.with_name('R10_GenImage_frozen_comparison_20261105')]:
        for p in sorted((base/'reference_shards').glob('*.jsonl')):
            for r in rows(p):
                if r.get('reference_ok'):cache.setdefault(r['aligned_pixel_sha256'],r)
    import torch
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    import torch.nn.functional as F
    fallback_events=[]
    original_conv=torch.nn.Conv2d.forward
    def bounded_conv(module,x):
        try:return original_conv(module,x)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        assert module.stride==(1,1) and module.dilation==(1,1) and module.padding_mode=='zeros','unsupported OOM convolution'
        tile=64;ph,pw=module.padding;hh=x.shape[-2];out=None
        fallback_events.append(dict(input_shape=list(x.shape),in_channels=module.in_channels,out_channels=module.out_channels,kernel=list(module.kernel_size),rows=tile,policy='convolution_only_after_OOM'))
        for start_row in range(0,hh,tile):
            stop=min(hh,start_row+tile);lo=max(0,start_row-ph);hi=min(hh,stop+ph);v=x[:,:,lo:hi,:]
            top=max(0,ph-start_row);bottom=max(0,stop+ph-hh)
            if top or bottom:v=F.pad(v,(0,0,top,bottom))
            part=F.conv2d(v,module.weight,module.bias,module.stride,(0,pw),module.dilation,module.groups)
            if out is None:out=torch.empty((x.shape[0],module.out_channels,hh,part.shape[-1]),device=x.device,dtype=part.dtype)
            out[:,:,start_row:stop,:]=part
        return out
    torch.nn.Conv2d.forward=bounded_conv
    vae=None;made=0;reused=0;outdir=ROOT/'reference_shards';outdir.mkdir(exist_ok=True)
    vp=Path(CFG['vae_source']);assert sha(vp/'config.json')=='d69281aa3f6a0f3c41aaf6778e35464fc6ee8a92e6ac8a8b1eb679f6df6423eb';assert sha(vp/'diffusion_pytorch_model.safetensors')=='a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815'
    for off in range(0,len(rr),CFG['shard_size']):
        if off//CFG['shard_size']%workers!=worker:continue
        marker=outdir/f'{off//CFG["shard_size"]:05d}.jsonl';part=rr[off:off+CFG['shard_size']]
        if marker.exists():
            saved=rows(marker);assert [r['id'] for r in part]==[r['id'] for r in saved]
            for r in saved:assert sha(r['R21_path'])==r['R21_sha256']
            continue
        assert shutil.disk_usage(ROOT).free>80*1024**3,'disk reserve below 80GiB'
        result=[]
        for r0 in part:
            r=dict(r0);cached=cache.get(r['aligned_pixel_sha256'])
            if cached is not None:
                assert sha(cached['R21_path'])==cached['R21_sha256']
                r.update({k:cached[k] for k in ['reference_conv_oom_fallbacks','reference_runtime_policy'] if k in cached});
                r.update({k:cached[k] for k in ['R21_path','R21_sha256','R21_pixel_sha256']});r.update(reference_ok=True,reference_reused_from=cached['id'],effective_vae_seed=cached.get('vae_seed'));reused+=1
            else:
                if vae is None:
                    from diffusers import AutoencoderKL
                    vae=AutoencoderKL.from_pretrained(vp,torch_dtype=torch.float16,local_files_only=True,use_safetensors=True).to('cuda:0').eval()
                    for p in vae.parameters():p.requires_grad_(False)
                assert sha(r['source_path'])==r['file_sha256']
                with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
                l,t=r['crop_left'],r['crop_top'];im=rgb.crop((l,t,l+r['aligned_width'],t+r['aligned_height']));assert pixel(im)==r['aligned_pixel_sha256']
                a=np.asarray(im).copy();x=torch.from_numpy(a).to('cuda:0',dtype=torch.float16).permute(2,0,1)[None]/255*2-1
                fallback_events.clear()
                with torch.inference_mode():
                    lat=vae.encode(x).latent_dist.sample(generator=torch.Generator(device='cuda:0').manual_seed(r['vae_seed']));scale=vae.config.scaling_factor;lat=lat*scale;y=vae.decode(lat/scale).sample;assert torch.isfinite(y).all();a=((y.float().clamp(-1,1)+1)/2*255)[0].permute(1,2,0).cpu().numpy().clip(0,255).astype(np.uint8)
                dest=ROOT/'references/R21'/r['id'][-2:]/(r['id']+'.png');dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');im=Image.fromarray(a,'RGB');im.save(tmp,'PNG');tmp.replace(dest)
                r.update(reference_conv_oom_fallbacks=list(fallback_events),reference_runtime_policy='original_conv_with_OOM_only_row_partition_fp16')
                r.update(reference_ok=True,R21_path=str(dest),R21_sha256=sha(dest),R21_pixel_sha256=pixel(im),reference_reused_from=None,effective_vae_seed=r['vae_seed']);cache[r['aligned_pixel_sha256']]=r;made+=1
            result.append(r)
        tmp=marker.with_suffix('.incoming');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result),encoding='utf-8');tmp.replace(marker);dump(ROOT/f'reference_progress_{worker}.json',dict(worker=worker,done_through=off+len(part),total=len(rr),created=made,reused=reused,seconds=time.time()-start));print('REFERENCES',worker,off+len(part),len(rr),made,reused,flush=True)
    dump(ROOT/f'reference_summary_{worker}.json',dict(status='COMPLETE',worker=worker,created=made,reused=reused,seconds=time.time()-start))
if __name__=='__main__':main()
