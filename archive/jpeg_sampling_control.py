#!/usr/bin/env python3
"""Fixed q80 JPEG 4:4:4 control on server, paired to original and main 4:2:0."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from tqdm import tqdm

from dual_reference_pilot import CKPTS, ScoreDataset, write_csv, read_csv
from models.dinov2_models_lora import DINOv2ModelWithLoRA

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    out=a.output;manifest=read_csv(out/'manifest.csv')
    control=out/'jpeg_q80_444';control.mkdir(exist_ok=True)
    entries=[];quality=[]
    for r in tqdm(manifest,desc='Encode 4:4:4'):
        with Image.open(r['source']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
        dst=control/f"{r['id']}.jpg"
        rgb.save(dst,'JPEG',quality=80,subsampling=0,optimize=False,progressive=False)
        with Image.open(dst) as im:decoded=im.convert('RGB')
        x=np.asarray(rgb,dtype=np.float32);y=np.asarray(decoded,dtype=np.float32)
        mse=float(np.mean((x-y)**2))
        quality.append({'id':r['id'],'group':r['group'],'psnr_db':float('inf') if mse==0 else 10*np.log10(255**2/mse),
                        'jpeg_path':str(dst),'jpeg_bytes':dst.stat().st_size})
        entries.append((r['id'],'80_444',str(dst)))
    write_csv(out/'jpeg_q80_444_quality.csv',quality)
    loader=DataLoader(ScoreDataset(entries),batch_size=16,shuffle=False,num_workers=4,pin_memory=True)
    torch.cuda.set_device(a.device)
    m={r['id']:r for r in manifest};qmet={r['id']:r for r in quality}
    for ckpt,path in CKPTS.items():
        print('LOAD',ckpt,flush=True)
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
        model.load_state_dict(torch.load(path,map_location='cpu')['model'],strict=True)
        model.to(a.device).eval()
        main_rows={r['id']:r for r in read_csv(out/f'paired_{ckpt}.csv') if r['q']=='80'}
        result=[]
        with torch.inference_mode():
            for images,ids,_ in tqdm(loader,desc=ckpt):
                scores=model(images.to(a.device,non_blocking=True)).sigmoid().flatten().cpu().tolist()
                for ident,s in zip(ids,scores):
                    main=main_rows[ident];orig=float(main['score_original']);s420=float(main['score_jpeg'])
                    result.append({'checkpoint':ckpt,'id':ident,'group':m[ident]['group'],
                                   'score_original':orig,'score_420':s420,'score_444':s,
                                   'delta_420':s420-orig,'delta_444':s-orig,
                                   'original_correct_fake':main['original_correct_fake'],
                                   'psnr_420_db':main['psnr_db'],'psnr_444_db':qmet[ident]['psnr_db']})
        write_csv(out/f'jpeg_q80_444_control_{ckpt}.csv',result)
        del model;torch.cuda.empty_cache()
    print('CONTROL_COMPLETE',flush=True)

if __name__=='__main__':main()
