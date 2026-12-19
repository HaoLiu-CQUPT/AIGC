#!/usr/bin/env python3
"""Exploratory q scan of Jq(R(x)) on pilot only; fixed q80 remains primary."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from dual_reference_pilot import CKPTS, QUALITIES, ScoreDataset, read_csv, write_csv
from models.dinov2_models_lora import DINOv2ModelWithLoRA

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--device',default='cuda:1');a=p.parse_args()
    out=a.output;metrics=read_csv(out/'vae_reconstruction_metrics.csv')
    root=out/'vae_jpeg_scan';root.mkdir(exist_ok=False)
    entries=[]
    for m in tqdm(metrics,desc='Encode JqR'):
        with Image.open(m['r_path']) as src:
            for q in QUALITIES:
                path=root/f'q{q}'/f"{m['id']}.jpg";path.parent.mkdir(exist_ok=True)
                src.save(path,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False)
                entries.append((m['id'],str(q),str(path)))
    loader=DataLoader(ScoreDataset(entries),batch_size=16,num_workers=4,pin_memory=True,persistent_workers=True)
    torch.cuda.set_device(a.device)
    all_summary=[]
    for ckpt,ckpt_path in CKPTS.items():
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
        model.load_state_dict(torch.load(ckpt_path,map_location='cpu')['model'],strict=True)
        model.to(a.device).eval()
        scores={}
        with torch.inference_mode():
            for images,ids,qs in tqdm(loader,desc=f'{ckpt} JqR'):
                vals=model(images.to(a.device,non_blocking=True)).sigmoid().flatten().cpu().tolist()
                scores.update({(ident,int(q)):float(v) for ident,q,v in zip(ids,qs,vals)})
        main={(r['id'],int(r['q'])):r for r in read_csv(out/f'paired_{ckpt}.csv')}
        rows=[]
        for m in metrics:
            for q in QUALITIES:
                r=main[(m['id'],q)];sx=float(r['score_original']);sjx=float(r['score_jpeg']);sjr=scores[(m['id'],q)]
                rows.append({'checkpoint':ckpt,'id':m['id'],'group':m['group'],'q':q,
                             's_x':sx,'s_jx':sjx,'s_jrx':sjr,'left_gap':sx-sjx,
                             'right_gap':sjr-sx,'dual_order':int(sjx<sx<sjr),
                             'original_correct_fake':r['original_correct_fake']})
        write_csv(out/f'dual_order_qscan_{ckpt}.csv',rows)
        for group in ('Real','SD2.1','SD3.5','FLUX.1','All fake','Correct fake'):
            for q in QUALITIES:
                rr=[r for r in rows if r['q']==q and (r['group']==group or
                    (group=='All fake' and r['group']!='Real') or
                    (group=='Correct fake' and r['original_correct_fake']=='1'))]
                ordered=[r for r in rr if r['dual_order']==1]
                all_summary.append({'checkpoint':ckpt,'group':group,'q':q,'n':len(rr),
                                    'dual_order_n':len(ordered),'dual_order_fraction':len(ordered)/len(rr),
                                    'left_gap_median_ordered':float(np.median([r['left_gap'] for r in ordered])) if ordered else '',
                                    'right_gap_median_ordered':float(np.median([r['right_gap'] for r in ordered])) if ordered else ''})
        del model;torch.cuda.empty_cache()
    write_csv(out/'dual_order_qscan_summary.csv',all_summary)
    post=[]
    for ckpt in CKPTS:
        rows=read_csv(out/f'dual_order_qscan_{ckpt}.csv')
        byid={}
        for r in rows:byid.setdefault(r['id'],[]).append(r)
        for group in ('Real','SD2.1','SD3.5','FLUX.1','All fake','Correct fake'):
            items=[rr for rr in byid.values() if rr[0]['group']==group or
                   (group=='All fake' and rr[0]['group']!='Real') or
                   (group=='Correct fake' and rr[0]['original_correct_fake']=='1')]
            post.append({'checkpoint':ckpt,'group':group,'n':len(items),
                         'any_q_dual_order_n':sum(any(r['dual_order']=='1' for r in rr) for rr in items),
                         'any_q_dual_order_fraction':sum(any(r['dual_order']=='1' for r in rr) for rr in items)/len(items),
                         'label':'posthoc per-image upper bound, not deployable'})
    write_csv(out/'dual_order_posthoc_upper_bound.csv',post)
    print('VAE_QSCAN_COMPLETE',flush=True)

if __name__=='__main__':main()
