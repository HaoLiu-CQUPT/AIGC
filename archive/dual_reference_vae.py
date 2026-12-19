#!/usr/bin/env python3
"""Server-side SD2.1 VAE paired branches at fixed JPEG q80."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from tqdm import tqdm

from dual_reference_pilot import CKPTS, ScoreDataset, read_csv, write_csv
from models.dinov2_models_lora import DINOv2ModelWithLoRA

def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path);p.add_argument('--vae',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--q',type=int,default=80)
    a=p.parse_args();out=a.output
    manifest=read_csv(out/'manifest.csv')
    recdir=out/'vae_reconstruction';recdir.mkdir(exist_ok=False)
    (out/'vae_config.json').write_text(json.dumps({
        'vae':str(a.vae),'vae_dtype':'float16','source':'sd2-community/stable-diffusion-2-1/vae',
        'method':'repository Reconstruction/vae_rec.py: center crop to multiples of 8; normalize [-1,1]; sample posterior; decode; uint8 RGB',
        'latent_seed':'SHA256(image id) first 8 hex as integer, per-image GPU generator',
        'image_format_R':'PNG','matched_jpeg_quality':a.q,'jpeg_subsampling':2,
        'device':a.device,'content_flag_rule':'PSNR from aligned crop < 20 dB or RGB MAE > 25',
        'note':'Original JPEG x and R(x) PNG differ in file format. Matched JPEG contrast is primary VAE attribution.'
    },indent=2),encoding='utf8')
    torch.cuda.set_device(a.device)
    vae=AutoencoderKL.from_pretrained(a.vae,torch_dtype=torch.float16,
                                      use_safetensors=True,local_files_only=True)
    vae.to(a.device).eval()
    metrics=[];entries=[]
    with torch.inference_mode():
        for r in tqdm(manifest,desc='VAE reconstruct'):
            with Image.open(r['source']) as im:
                image=ImageOps.exif_transpose(im).convert('RGB')
            width,height=image.size
            nw,nh=(width//8)*8,(height//8)*8
            left=(width-nw)//2;top=(height-nh)//2
            crop=image.crop((left,top,left+nw,top+nh))
            x=torch.from_numpy(np.asarray(crop).copy()).to(a.device,dtype=torch.float16)
            x=(x.permute(2,0,1).unsqueeze(0)/255)*2-1
            gen=torch.Generator(device=a.device).manual_seed(int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16))
            latents=vae.encode(x).latent_dist.sample(generator=gen)
            scale=getattr(vae.config,'scaling_factor',0.18215)
            latents=latents*scale
            y=vae.decode(latents/scale).sample
            arr=((y.float().clamp(-1,1)+1)/2*255).squeeze(0).permute(1,2,0).cpu().numpy().clip(0,255).astype(np.uint8)
            reconstructed=Image.fromarray(arr,'RGB')
            rpath=recdir/f"{r['id']}.png";jpath=recdir/f"{r['id']}_q{a.q}.jpg"
            reconstructed.save(rpath,'PNG')
            reconstructed.save(jpath,'JPEG',quality=a.q,subsampling=2,optimize=False,progressive=False)
            diff=np.asarray(crop,dtype=np.float32)-arr.astype(np.float32)
            mse=float(np.mean(diff**2));mae=float(np.mean(np.abs(diff)))
            psnr=10*np.log10(255**2/mse) if mse>0 else float('inf')
            metrics.append({'id':r['id'],'group':r['group'],'source':r['source'],
                            'original_width':width,'original_height':height,
                            'reconstruction_width':nw,'reconstruction_height':nh,
                            'crop_left':left,'crop_top':top,'content_psnr_db':psnr,
                            'content_mae':mae,'content_change_flag':int(psnr<20 or mae>25),
                            'r_path':str(rpath),'jr_path':str(jpath)})
            entries.extend([(r['id'],'R',str(rpath)),(r['id'],'JR',str(jpath))])
    write_csv(out/'vae_reconstruction_metrics.csv',metrics)
    del vae;torch.cuda.empty_cache()
    loader=DataLoader(ScoreDataset(entries),batch_size=16,shuffle=False,
                      num_workers=4,pin_memory=True,persistent_workers=True)
    meta={r['id']:r for r in metrics}
    for ckpt,ckpt_path in CKPTS.items():
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,
                                   lora_alpha=1,lora_targets=None)
        model.load_state_dict(torch.load(ckpt_path,map_location='cpu')['model'],strict=True)
        model.to(a.device).eval()
        scores={}
        with torch.inference_mode():
            for images,ids,branch in tqdm(loader,desc=f'{ckpt} VAE'):
                values=model(images.to(a.device,non_blocking=True)).sigmoid().flatten().cpu().tolist()
                scores.update({(ident,b):float(v) for ident,b,v in zip(ids,branch,values)})
        main={r['id']:r for r in read_csv(out/f'paired_{ckpt}.csv') if int(r['q'])==a.q}
        rows=[]
        for ident,m in meta.items():
            orig=float(main[ident]['score_original']);j=float(main[ident]['score_jpeg'])
            rec=scores[(ident,'R')];jr=scores[(ident,'JR')]
            rows.append({'checkpoint':ckpt,'id':ident,'group':m['group'],'q':a.q,
                         's_x':orig,'s_jx':j,'s_rx':rec,'s_jrx':jr,
                         'delta_jpeg':j-orig,'delta_vae_raw':rec-orig,
                         'delta_vae_matched_jpeg':jr-j,'right_gap':jr-orig,
                         'dual_order':int(j<orig<jr),'original_correct_fake':main[ident]['original_correct_fake'],
                         'content_psnr_db':m['content_psnr_db'],
                         'content_mae':m['content_mae'],'content_change_flag':m['content_change_flag'],
                         'source':m['source'],'jx_path':main[ident]['jpeg_path'],
                         'rx_path':m['r_path'],'jrx_path':m['jr_path']})
        write_csv(out/f'four_branch_{ckpt}.csv',rows)
        del model;torch.cuda.empty_cache()
    print('VAE_FOUR_BRANCH_COMPLETE',out,flush=True)

if __name__=='__main__':main()
