#!/usr/bin/env python3
"""Summarize fixed-q four-branch contrasts and dual order on server."""
import argparse
import csv
from pathlib import Path
import numpy as np

def read(path):
    with open(path,newline='',encoding='utf8') as f:return list(csv.DictReader(f))

def write(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output
    summary=[];sensitivity=[];margins=[]
    for ckpt in ('reproduced','author'):
        rows=read(out/f'four_branch_{ckpt}.csv')
        for group in ('Real','SD2.1','SD3.5','FLUX.1','All fake','Correct fake'):
            rr=[r for r in rows if r['group']==group or
                (group=='All fake' and r['group']!='Real') or
                (group=='Correct fake' and r['original_correct_fake']=='1')]
            arr=lambda key:np.array([float(r[key]) for r in rr])
            dj=arr('delta_jpeg');dv=arr('delta_vae_raw');dm=arr('delta_vae_matched_jpeg')
            left=arr('s_x')-arr('s_jx');right=arr('s_jrx')-arr('s_x')
            order=np.array([int(r['dual_order']) for r in rr],dtype=float)
            ordered=order>0
            margins.append({'checkpoint':ckpt,'group':group,'q':80,'n':len(rr),
                            'strict_order_n':int(sum(order)),
                            'both_gaps_ge_0_01_n':int(np.sum((left>=.01)&(right>=.01))),
                            'both_gaps_ge_0_05_n':int(np.sum((left>=.05)&(right>=.05))),
                            'left_gap_median_among_ordered':float(np.median(left[ordered])) if any(ordered) else '',
                            'right_gap_median_among_ordered':float(np.median(right[ordered])) if any(ordered) else ''})
            summary.append({'checkpoint':ckpt,'group':group,'q':80,'n':len(rr),
                            'median_s_x':float(np.median(arr('s_x'))),
                            'median_s_jx':float(np.median(arr('s_jx'))),
                            'median_s_rx':float(np.median(arr('s_rx'))),
                            'median_s_jrx':float(np.median(arr('s_jrx'))),
                            'jpeg_delta_median':float(np.median(dj)),
                            'vae_raw_delta_median':float(np.median(dv)),
                            'vae_matched_jpeg_delta_median':float(np.median(dm)),
                            'vae_matched_positive_fraction':float(np.mean(dm>0)),
                            'right_gap_positive_fraction':float(np.mean(right>0)),
                            'dual_order_n':int(sum(order)),
                            'dual_order_fraction':float(np.mean(order)),
                            'dual_order_left_gap_median':float(np.median(left[ordered])) if any(ordered) else '',
                            'dual_order_right_gap_median':float(np.median(right[ordered])) if any(ordered) else '',
                            'content_psnr_median_db':float(np.median(arr('content_psnr_db'))),
                            'content_change_flag_n':sum(r['content_change_flag']=='1' for r in rr)})
            for flag in ('0','1'):
                flagged=[r for r in rr if r['content_change_flag']==flag]
                if flagged:
                    sensitivity.append({'checkpoint':ckpt,'group':group,'content_change_flag':flag,
                                        'n':len(flagged),'dual_order_n':sum(r['dual_order']=='1' for r in flagged),
                                        'dual_order_fraction':sum(r['dual_order']=='1' for r in flagged)/len(flagged),
                                        'matched_vae_delta_median':float(np.median([float(r['delta_vae_matched_jpeg']) for r in flagged]))})
    write(out/'four_branch_summary.csv',summary)
    write(out/'four_branch_content_sensitivity.csv',sensitivity)
    write(out/'four_branch_margin_summary.csv',margins)
    for r in summary:
        print(r['checkpoint'],r['group'],'n',r['n'],
              'JPEG',f"{r['jpeg_delta_median']:+.3f}",
              'VAEraw',f"{r['vae_raw_delta_median']:+.3f}",
              'VAE|JPEG',f"{r['vae_matched_jpeg_delta_median']:+.3f}",
              'order',f"{r['dual_order_n']}/{r['n']}",
              'PSNR',f"{r['content_psnr_median_db']:.1f}",
              'flag',r['content_change_flag_n'])

if __name__=='__main__':main()
