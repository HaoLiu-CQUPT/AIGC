#!/usr/bin/env python3
"""Score completed VAE reconstruction files after a transient hub network stall."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dual_reference_pilot import CKPTS, ScoreDataset, read_csv, write_csv
from models.dinov2_models_lora import DINOv2ModelWithLoRA

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--q',type=int,default=80);a=p.parse_args()
    out=a.output;metrics=read_csv(out/'vae_reconstruction_metrics.csv')
    manifest=read_csv(out/'manifest.csv');assert len(metrics)==len(manifest)
    entries=[]
    for m in metrics:
        entries.extend([(m['id'],'R',m['r_path']),(m['id'],'JR',m['jr_path'])])
    loader=DataLoader(ScoreDataset(entries),batch_size=16,num_workers=4,pin_memory=True,persistent_workers=True)
    torch.cuda.set_device(a.device)
    for ckpt,path in CKPTS.items():
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
        model.load_state_dict(torch.load(path,map_location='cpu')['model'],strict=True)
        model.to(a.device).eval()
        scores={}
        with torch.inference_mode():
            for images,ids,branches in tqdm(loader,desc=f'{ckpt}-VAE-resume'):
                vals=model(images.to(a.device,non_blocking=True)).sigmoid().flatten().cpu().tolist()
                scores.update({(ident,b):float(v) for ident,b,v in zip(ids,branches,vals)})
        main={r['id']:r for r in read_csv(out/f'paired_{ckpt}.csv') if int(r['q'])==a.q}
        rows=[]
        for m in metrics:
            ident=m['id'];orig=float(main[ident]['score_original']);j=float(main[ident]['score_jpeg'])
            rec=scores[(ident,'R')];jr=scores[(ident,'JR')]
            rows.append({'checkpoint':ckpt,'id':ident,'group':m['group'],'q':a.q,
                         's_x':orig,'s_jx':j,'s_rx':rec,'s_jrx':jr,
                         'delta_jpeg':j-orig,'delta_vae_raw':rec-orig,
                         'delta_vae_matched_jpeg':jr-j,'right_gap':jr-orig,
                         'dual_order':int(j<orig<jr),'original_correct_fake':main[ident]['original_correct_fake'],
                         'content_psnr_db':m['content_psnr_db'],'content_mae':m['content_mae'],
                         'content_change_flag':m['content_change_flag'],
                         'source':m['source'],'jx_path':main[ident]['jpeg_path'],
                         'rx_path':m['r_path'],'jrx_path':m['jr_path']})
        write_csv(out/f'four_branch_{ckpt}.csv',rows)
        del model;torch.cuda.empty_cache()
    print('VAE_RESUME_COMPLETE',flush=True)

if __name__=='__main__':main()
