#!/usr/bin/env python3
"""Server-side DDA per-image JPEG experiment; never writes source data or checkpoints."""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, JpegImagePlugin, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from evaluate_dda_coco import IMAGE_SUFFIXES
from models.dinov2_models_lora import DINOv2ModelWithLoRA

# The DDA wrapper calls torch.hub.load('facebookresearch/dinov2', ...). Resolve
# that same hubconf from the existing server cache so GitHub availability does
# not change whether a checkpoint can be evaluated.
_HUB_LOAD = torch.hub.load
_DINO_HUB = '/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main'
def _cached_dino_hub(repo_or_dir, model, *args, **kwargs):
    if repo_or_dir == 'facebookresearch/dinov2':
        return _HUB_LOAD(_DINO_HUB, model, *args, source='local', **kwargs)
    return _HUB_LOAD(repo_or_dir, model, *args, **kwargs)
torch.hub.load = _cached_dino_hub

ROOT = Path('/srv/aigc/DDA_data/eval')
REAL = ROOT / 'MSCOCO-val2017/extracted/val2017'
FAKE = ROOT / 'DDA-COCO/extracted/DDA-COCO'
DIRS = {'Real': REAL, 'SD2.1': FAKE / 'stable-diffusion-2-1/val2017',
        'SD3.5': FAKE / 'stable-diffusion-3.5-large/val2017',
        'FLUX.1': FAKE / 'FLUX.1/val2017'}
CKPTS = {
    'reproduced': Path('/home/researcher/av_deepfake/DDA/outputs/dda_full_reproduction_20260918_203615/model_epoch_0.pth'),
    'author': Path('/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth'),
}
QUALITIES = [100, 95, 90, 85, 80, 75, 60, 40]
SEED = 20260922
TRANSFORM = transforms.Compose([
    transforms.CenterCrop(336), transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),
])

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def make_manifest(out, n, offset, exclude_manifest=None):
    rng = random.Random(SEED)
    excluded=set()
    if exclude_manifest:
        excluded={r['source'] for r in read_csv(exclude_manifest)}
    rows = []
    for group, folder in DIRS.items():
        paths = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and str(p) not in excluded)
        if len(paths) < offset + n:
            raise RuntimeError(f'{group}: only {len(paths)} files, need {offset+n}')
        sampled = rng.sample(paths, offset + n)[offset:]
        for p in sampled:
            with Image.open(p) as im:
                fmt, width, height = im.format, *im.size
                quant = getattr(im, 'quantization', None)
                qhash = hashlib.sha256(json.dumps(quant, sort_keys=True).encode()).hexdigest() if quant else ''
                sampling = JpegImagePlugin.get_sampling(im) if fmt == 'JPEG' else ''
                qmean = round(float(np.mean([v for tab in quant.values() for v in tab])), 3) if quant else ''
            rows.append({'id': f'{group.replace(".", "").replace("/", "")}_{p.stem}',
                         'group': group, 'label': int(group != 'Real'), 'source': str(p),
                         'format': fmt, 'width': width, 'height': height,
                         'bytes': p.stat().st_size, 'sha256': sha256_file(p),
                         'jpeg_sampling': sampling, 'jpeg_quant_sha256': qhash,
                         'jpeg_quant_mean': qmean, 'seed': SEED, 'sample_offset': offset})
        print(f'MANIFEST {group} available={len(paths)} selected={n}', flush=True)
    write_csv(out / 'manifest.csv', rows)
    return rows

def make_jpegs(out, manifest):
    quality_rows=[]
    for row in tqdm(manifest, desc='Encode JPEG'):
        with Image.open(row['source']) as src:
            rgb = ImageOps.exif_transpose(src).convert('RGB')
        x = np.asarray(rgb, dtype=np.float32)
        for q in QUALITIES:
            dst = out / 'jpeg' / f'q{q}' / f'{row["id"]}.jpg'
            dst.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dst, 'JPEG', quality=q, subsampling=2, optimize=False,
                     progressive=False)
            with Image.open(dst) as check:
                y=np.asarray(check.convert('RGB'), dtype=np.float32)
            mse=float(np.mean((x-y)**2))
            quality_rows.append({'id':row['id'], 'group':row['group'], 'q':q,
                                 'jpeg_path':str(dst), 'jpeg_bytes':dst.stat().st_size,
                                 'psnr_db':float('inf') if mse==0 else 10*np.log10(255**2/mse),
                                 'mae':float(np.mean(np.abs(x-y)))})
    write_csv(out/'jpeg_quality.csv', quality_rows)

class ScoreDataset(Dataset):
    def __init__(self, entries): self.entries=entries
    def __len__(self): return len(self.entries)
    def __getitem__(self, i):
        ident, q, path = self.entries[i]
        with Image.open(path) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB')
            tensor=TRANSFORM(rgb)
        return tensor, ident, q

def score(out, manifest, device, batch_size, workers):
    entries=[]
    for row in manifest:
        entries.append((row['id'], 'original', row['source']))
        for q in QUALITIES:
            entries.append((row['id'], str(q), str(out/'jpeg'/f'q{q}'/f'{row["id"]}.jpg')))
    loader=DataLoader(ScoreDataset(entries),batch_size=batch_size,shuffle=False,
                      num_workers=workers,pin_memory=True,persistent_workers=workers>0)
    torch.cuda.set_device(device)
    for name, ckpt in CKPTS.items():
        print(f'LOAD {name} {ckpt}',flush=True)
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,
                                   lora_alpha=1,lora_targets=None)
        state=torch.load(ckpt,map_location='cpu')
        model.load_state_dict(state['model'],strict=True)
        model.to(device).eval()
        rows=[]
        with torch.inference_mode():
            for images, ids, qs in tqdm(loader,desc=name):
                values=model(images.to(device,non_blocking=True)).sigmoid().flatten().cpu().tolist()
                rows.extend({'checkpoint':name,'id':ident,'q':q,'fake_score':float(v)}
                            for ident,q,v in zip(ids,qs,values))
        write_csv(out/f'scores_{name}.csv',rows)
        del model, state
        torch.cuda.empty_cache()

def summarize(out, manifest):
    qualities={(r['id'],int(r['q'])):r for r in read_csv(out/'jpeg_quality.csv')}
    all_rows=[]; summaries=[]
    groups=['Real','SD2.1','SD3.5','FLUX.1','All fake','Correct fake']
    for ckpt in CKPTS:
        vals={(r['id'],r['q']):float(r['fake_score']) for r in read_csv(out/f'scores_{ckpt}.csv')}
        rows=[]
        for m in manifest:
            s0=vals[(m['id'],'original')]
            for q in QUALITIES:
                sq=vals[(m['id'],str(q))]; qr=qualities[(m['id'],q)]
                rows.append({'checkpoint':ckpt,'id':m['id'],'group':m['group'],
                             'label':m['label'],'q':q,'score_original':s0,
                             'score_jpeg':sq,'delta':sq-s0,
                             'original_correct_fake':int(m['group']!='Real' and s0>=0.5),
                             'fake_to_real':int(m['group']!='Real' and s0>=0.5 and sq<0.5),
                             'real_to_fake':int(m['group']=='Real' and s0<0.5 and sq>=0.5),
                             'psnr_db':qr['psnr_db'],'mae':qr['mae'],
                             'source':m['source'],'jpeg_path':qr['jpeg_path']})
        write_csv(out/f'paired_{ckpt}.csv',rows)
        all_rows.extend(rows)
        for group in groups:
            for q in QUALITIES:
                subset=[r for r in rows if r['q']==q and (r['group']==group or
                        (group=='All fake' and r['group']!='Real') or
                        (group=='Correct fake' and r['original_correct_fake']))]
                d=np.array([r['delta'] for r in subset],dtype=float)
                summaries.append({'checkpoint':ckpt,'group':group,'q':q,'n':len(d),
                                  'baseline_median':float(np.median([r['score_original'] for r in subset])),
                                  'delta_median':float(np.median(d)),'delta_mean':float(np.mean(d)),
                                  'delta_p10':float(np.quantile(d,.1)),'delta_p90':float(np.quantile(d,.9)),
                                  'decline_fraction':float(np.mean(d<0)),
                                  'fake_to_real_fraction':float(np.mean([r['fake_to_real'] for r in subset])),
                                  'real_to_fake_fraction':float(np.mean([r['real_to_fake'] for r in subset])),
                                  'psnr_median_db':float(np.median([float(r['psnr_db']) for r in subset]))})
    write_csv(out/'jpeg_summary.csv',summaries)
    return all_rows,summaries

def plot(out, all_rows, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'Real':'#333333','SD2.1':'#0072B2','SD3.5':'#D55E00','FLUX.1':'#009E73'}
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,ckpt in zip(axes,CKPTS):
        for group,color in colors.items():
            rr=[r for r in summaries if r['checkpoint']==ckpt and r['group']==group]
            ax.plot([r['q'] for r in rr],[r['delta_median'] for r in rr],'-o',label=group,color=color)
            ax.fill_between([r['q'] for r in rr],[r['delta_p10'] for r in rr],
                            [r['delta_p90'] for r in rr],color=color,alpha=.10)
        ax.axhline(0,color='gray',lw=1);ax.set_title(ckpt)
        ax.set_xlabel('JPEG quality q'); ax.invert_xaxis();ax.grid(alpha=.2)
    axes[0].set_ylabel('Fake score change (JPEG - original)')
    axes[1].legend();fig.tight_layout();fig.savefig(out/'jpeg_scan.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,ckpt in zip(axes,CKPTS):
        for group,color in colors.items():
            rr=[r for r in summaries if r['checkpoint']==ckpt and r['group']==group]
            ax.plot([r['q'] for r in rr],[r['decline_fraction'] for r in rr],'-o',label=group,color=color)
        ax.set_title(ckpt);ax.set_xlabel('JPEG quality q');ax.invert_xaxis();ax.grid(alpha=.2)
    axes[0].set_ylabel('Fraction with lower fake score')
    axes[1].legend();fig.tight_layout();fig.savefig(out/'jpeg_decline_fraction.png',dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--n',type=int,default=100)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--device',default='cuda:3')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--exclude-manifest',type=Path)
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    cfg={'n_per_group':args.n,'offset':args.offset,'seed':SEED,'qualities':QUALITIES,
         'jpeg':{'encoder':'Pillow/libjpeg','subsampling':2,'optimize':False,'progressive':False},
         'decode':'Pillow Image.open, EXIF transpose, RGB conversion',
         'model_preprocessing':'CenterCrop(336), ToTensor, CLIP Normalize matching evaluate_dda_coco.py',
         'checkpoints':{k:str(v) for k,v in CKPTS.items()},'device':args.device,
         'batch_size':args.batch_size,'workers':args.workers,
         'exclude_manifest':str(args.exclude_manifest) if args.exclude_manifest else None,
         'command':f'python dual_reference_pilot.py --output {out} --n {args.n} --offset {args.offset} --device {args.device} --batch-size {args.batch_size} --workers {args.workers}'}
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    manifest=make_manifest(out,args.n,args.offset,args.exclude_manifest)
    make_jpegs(out,manifest)
    score(out,manifest,args.device,args.batch_size,args.workers)
    rows,summaries=summarize(out,manifest)
    # Plotting and example montage use the standalone Pillow finalizer.
    print('COMPLETE',out,flush=True)

if __name__=='__main__': main()
