#!/usr/bin/env python3
"""One-shot locked-set JPEG construction and DDA scoring for two checkpoints."""
import argparse, csv, json
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from tqdm import tqdm

from dual_reference_pilot import CKPTS, ScoreDataset, write_csv, read_csv
from models.dinov2_models_lora import DINOv2ModelWithLoRA

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('out',type=Path); ap.add_argument('--device',default='cuda:3'); ap.add_argument('--batch-size',type=int,default=16); a=ap.parse_args()
    out=a.out; manifest=read_csv(out/'locked_test_manifest.csv'); work=out/'locked_test'; work.mkdir(exist_ok=False)
    write_csv(work/'manifest.csv',manifest)
    (work/'inference_config.json').write_text(json.dumps({'q':80,'jpeg_main_subsampling':2,'jpeg_control_subsampling':0,'optimize':False,'progressive':False,'device':a.device,'batch_size':a.batch_size,'preprocessing':'CenterCrop(336),ToTensor,CLIP normalization via dual_reference_pilot.ScoreDataset'},indent=2),encoding='utf-8')
    entries=[]; qrows=[]
    for r in tqdm(manifest,desc='JPEG 420/444'):
        with Image.open(r['source']) as im: rgb=ImageOps.exif_transpose(im).convert('RGB')
        x=np.asarray(rgb,dtype=np.float32)
        for branch,sub in [('J80_420',2),('J80_444',0)]:
            p=work/branch/f"{r['id']}.jpg"; p.parent.mkdir(exist_ok=True)
            rgb.save(p,'JPEG',quality=80,subsampling=sub,optimize=False,progressive=False)
            with Image.open(p) as im: y=np.asarray(im.convert('RGB'),dtype=np.float32)
            mse=float(np.mean((x-y)**2)); mae=float(np.mean(np.abs(x-y)))
            qrows.append({'id':r['id'],'base_image_id':r['base_image_id'],'group':r['group'],'branch':branch,'path':str(p),'psnr_db':float('inf') if mse==0 else 10*np.log10(255**2/mse),'mae':mae,'bytes':p.stat().st_size})
            entries.append((r['id'],branch,str(p)))
        entries.append((r['id'],'original',r['source']))
    write_csv(work/'jpeg_quality.csv',qrows)
    loader=DataLoader(ScoreDataset(entries),batch_size=a.batch_size,shuffle=False,num_workers=4,pin_memory=True,persistent_workers=True)
    torch.cuda.set_device(a.device); meta={r['id']:r for r in manifest}; qm={(r['id'],r['branch']):r for r in qrows}
    for ckpt,path in CKPTS.items():
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
        model.load_state_dict(torch.load(path,map_location='cpu')['model'],strict=True); model.to(a.device).eval()
        scores={}
        with torch.inference_mode():
            for images,ids,branches in tqdm(loader,desc=ckpt):
                vals=model(images.to(a.device,non_blocking=True)).sigmoid().flatten().cpu().tolist()
                scores.update({(i,b):float(v) for i,b,v in zip(ids,branches,vals)})
        paired=[]; control=[]
        for ident,m in meta.items():
            sx=scores[(ident,'original')]; s420=scores[(ident,'J80_420')]; s444=scores[(ident,'J80_444')]
            paired.append({'checkpoint':ckpt,'id':ident,'group':m['group'],'label':m['label'],'q':80,'score_original':sx,'score_jpeg':s420,'delta':s420-sx,'original_correct_fake':int(m['group']!='Real' and sx>=.5),'fake_to_real':int(m['group']!='Real' and sx>=.5 and s420<.5),'real_to_fake':int(m['group']=='Real' and sx<.5 and s420>=.5),'psnr_db':qm[(ident,'J80_420')]['psnr_db'],'mae':qm[(ident,'J80_420')]['mae'],'source':m['source'],'jpeg_path':qm[(ident,'J80_420')]['path']})
            control.append({'checkpoint':ckpt,'id':ident,'base_image_id':m['base_image_id'],'group':m['group'],'label':m['label'],'s_x':sx,'s_jx_420':s420,'s_jx_444':s444,'delta_420':s420-sx,'delta_444':s444-sx,'psnr_420':qm[(ident,'J80_420')]['psnr_db'],'psnr_444':qm[(ident,'J80_444')]['psnr_db']})
        write_csv(work/f'paired_{ckpt}.csv',paired); write_csv(work/f'jpeg_q80_444_control_{ckpt}.csv',control)
        del model; torch.cuda.empty_cache()
    print('LOCKED_JPEG_SCORING_COMPLETE',len(manifest),flush=True)
if __name__=='__main__': main()
