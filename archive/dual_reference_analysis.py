#!/usr/bin/env python3
"""Server-side fixed-q and exploratory upper-bound statistics."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

GROUPS=['Real','SD2.1','SD3.5','FLUX.1','All fake','Correct fake']
CKPTS=['reproduced','author']

def read(path):
    with open(path,newline='',encoding='utf8') as f:return list(csv.DictReader(f))

def write(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def belongs(r,g):
    return r['group']==g or (g=='All fake' and r['group']!='Real') or (g=='Correct fake' and r['original_correct_fake']=='1')

def bootstrap_ci(a,stat,seed=42):
    if len(a)==0:return [None,None]
    rng=np.random.default_rng(seed)
    vals=np.empty(2000)
    for k in range(2000):vals[k]=stat(a[rng.integers(0,len(a),len(a))])
    return [float(x) for x in np.quantile(vals,[.025,.975])]

def fixed(out,q):
    result=[]
    for ckpt in CKPTS:
        rows=[r for r in read(out/f'paired_{ckpt}.csv') if int(r['q'])==q]
        for g in GROUPS:
            rr=[r for r in rows if belongs(r,g)]
            d=np.array([float(r['delta']) for r in rr]);base=np.array([float(r['score_original']) for r in rr]);post=np.array([float(r['score_jpeg']) for r in rr])
            psnr=np.array([float(r['psnr_db']) for r in rr]);down=(d<0).astype(float)
            if g=='Real':flip=((base<.5)&(post>=.5)).astype(float)
            else:flip=((base>=.5)&(post<.5)).astype(float)
            result.append({'checkpoint':ckpt,'group':g,'q':q,'n':len(rr),
                           'original_correct_n':int(np.sum(base<.5 if g=='Real' else base>=.5)),
                           'score_original_median':float(np.median(base)),
                           'score_jpeg_median':float(np.median(post)),
                           'delta_median':float(np.median(d)),
                           'delta_median_ci95_low':bootstrap_ci(d,np.median)[0],
                           'delta_median_ci95_high':bootstrap_ci(d,np.median)[1],
                           'delta_p10':float(np.quantile(d,.1)),'delta_p90':float(np.quantile(d,.9)),
                           'decline_n':int(sum(down)),'decline_fraction':float(np.mean(down)),
                           'decline_ci95_low':bootstrap_ci(down,np.mean)[0],
                           'decline_ci95_high':bootstrap_ci(down,np.mean)[1],
                           'flip_n':int(sum(flip)),'flip_fraction':float(np.mean(flip)),
                           'psnr_median_db':float(np.median(psnr))})
    write(out/f'fixed_q{q}_summary.csv',result)
    return result

def upper(out):
    rows=[]
    for ckpt in CKPTS:
        full=read(out/f'paired_{ckpt}.csv')
        grouped={}
        for r in full:grouped.setdefault(r['id'],[]).append(r)
        for g in GROUPS:
            items=[rr for rr in grouped.values() if belongs(rr[0],g)]
            n=len(items)
            rows.append({'checkpoint':ckpt,'group':g,'n':n,
                         'any_q_decrease_fraction':sum(any(float(r['delta'])<0 for r in rr) for rr in items)/n,
                         'any_q_fake_to_real_fraction':sum(any(r['fake_to_real']=='1' for r in rr) for rr in items)/n,
                         'median_best_delta':float(np.median([min(float(r['delta']) for r in rr) for rr in items])),
                         'label':'exploratory per-image posthoc upper bound; not deployable fixed q'})
    write(out/'posthoc_upper_bound.csv',rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--q',type=int,default=80);a=p.parse_args()
    r=fixed(a.output,a.q);upper(a.output)
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
