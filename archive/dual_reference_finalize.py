#!/usr/bin/env python3
"""Plot and audit server-side DDA JPEG experiment outputs with Pillow."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

QUALITIES=[100,95,90,85,80,75,60,40]
GROUPS=['Real','SD2.1','SD3.5','FLUX.1']
COLORS={'Real':'#444444','SD2.1':'#1672B5','SD3.5':'#D55E00','FLUX.1':'#009E73'}

def read(path):
    with open(path,newline='',encoding='utf8') as f: return list(csv.DictReader(f))

def font(size):
    p='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    try: return ImageFont.truetype(p,size)
    except OSError: return ImageFont.load_default()

def chart(out,summary,metric,title,ymin,ymax,name):
    W,H=1500,620
    im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    d.text((40,18),title,fill='black',font=font(27))
    for j,ckpt in enumerate(['reproduced','author']):
        x0=80+j*735; x1=x0+650; y0=90; y1=520
        d.rectangle((x0,y0,x1,y1),outline='#555555',width=2)
        d.text((x0+8,y0+8),ckpt,fill='black',font=font(19))
        for tick in np.linspace(ymin,ymax,5):
            yy=y1-(tick-ymin)/(ymax-ymin)*(y1-y0)
            d.line((x0,yy,x1,yy),fill='#e8e8e8',width=1)
            d.text((x0-62,yy-8),f'{tick:+.2f}',fill='#555555',font=font(13))
        if ymin<0<ymax:
            yy=y1-(0-ymin)/(ymax-ymin)*(y1-y0)
            d.line((x0,yy,x1,yy),fill='#777777',width=2)
        for q in QUALITIES:
            xx=x0+(100-q)/60*(x1-x0)
            d.text((xx-12,y1+6),str(q),fill='black',font=font(13))
        for k,group in enumerate(GROUPS):
            rows={int(r['q']):r for r in summary if r['checkpoint']==ckpt and r['group']==group}
            pts=[]
            for q in QUALITIES:
                v=float(rows[q][metric]);xx=x0+(100-q)/60*(x1-x0)
                yy=y1-(v-ymin)/(ymax-ymin)*(y1-y0);pts.append((xx,yy))
            d.line(pts,fill=COLORS[group],width=4)
            for xx,yy in pts:d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=COLORS[group])
            d.text((x0+15+k*150,555),group,fill=COLORS[group],font=font(16))
    im.save(out/name)

def montage(out,ckpt,q=80):
    rows=[r for r in read(out/f'paired_{ckpt}.csv') if int(r['q'])==q and int(r['original_correct_fake'])]
    selected=[]
    for group in GROUPS[1:]:
        rr=sorted((r for r in rows if r['group']==group),key=lambda r:float(r['delta']))
        selected += [(group,'strong decrease',r) for r in rr[:2]]
        selected += [(group,'failure / increase',r) for r in rr[-2:]]
    w,h=1120,12*250+60
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
    d.text((20,10),f'{ckpt}: original vs JPEG q={q}, correctly detected fakes',font=font(22),fill='black')
    for i,(group,tag,r) in enumerate(selected):
        y=55+i*250
        for j,key in enumerate(('source','jpeg_path')):
            with Image.open(r[key]) as src:
                rgb=ImageOps.exif_transpose(src).convert('RGB')
                rgb.thumbnail((350,225))
                im.paste(rgb,(10+j*365,y))
        label=f"{group} {tag} | {r['id']} | {float(r['score_original']):.3f} -> {float(r['score_jpeg']):.3f} | delta {float(r['delta']):+.3f} | PSNR {float(r['psnr_db']):.1f} dB"
        d.text((740,y+50),label[:60],font=font(15),fill='black')
        d.text((740,y+72),label[60:120],font=font(15),fill='black')
    im.save(out/f'examples_{ckpt}_q{q}.jpg',quality=90)

def histogram(out,q=80):
    w,h=1480,650
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
    d.text((40,15),f'JPEG q={q}: per-image fake score change distribution',fill='black',font=font(26))
    bins=np.linspace(-1,1,41)
    for k,ckpt in enumerate(('reproduced','author')):
        x0=80+k*720;x1=x0+640;y0=80;y1=540
        d.rectangle((x0,y0,x1,y1),outline='#555555',width=2)
        d.text((x0+10,y0+10),ckpt,fill='black',font=font(18))
        rows=[r for r in read(out/f'paired_{ckpt}.csv') if int(r['q'])==q]
        for group in GROUPS:
            vals=np.array([float(r['delta']) for r in rows if r['group']==group])
            hist,_=np.histogram(vals,bins=bins)
            pts=[]
            for j,count in enumerate(hist):
                xx=x0+(j+.5)/len(hist)*(x1-x0)
                yy=y1-min(count/55,1)*(y1-y0)
                pts.append((xx,yy))
            d.line(pts,fill=COLORS[group],width=3)
        zero=x0+.5*(x1-x0)
        d.line((zero,y0,zero,y1),fill='#aaaaaa',width=1)
        for tick in (-1,-.5,0,.5,1):
            xx=x0+(tick+1)/2*(x1-x0)
            d.text((xx-14,y1+7),str(tick),fill='black',font=font(13))
        for j,group in enumerate(GROUPS):
            d.text((x0+15+j*145,585),group,fill=COLORS[group],font=font(16))
    im.save(out/f'jpeg_q{q}_delta_hist.png')

def audit(out):
    manifest=read(out/'manifest.csv')
    counts={g:sum(r['group']==g for r in manifest) for g in GROUPS}
    score_counts={ckpt:len(read(out/f'scores_{ckpt}.csv')) for ckpt in ('reproduced','author')}
    paired_counts={ckpt:len(read(out/f'paired_{ckpt}.csv')) for ckpt in ('reproduced','author')}
    summary=read(out/'jpeg_summary.csv')
    print(json.dumps({'counts':counts,'score_counts':score_counts,'paired_counts':paired_counts,
                      'summary_rows':len(summary)},indent=2))
    assert all(v==counts['Real'] for v in counts.values())
    assert all(v==sum(counts.values())*9 for v in score_counts.values())
    assert all(v==sum(counts.values())*8 for v in paired_counts.values())
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args()
    out=args.output;summary=audit(out)
    chart(out,summary,'delta_median','Median fake score change after JPEG',-.8,.15,'jpeg_scan.png')
    chart(out,summary,'decline_fraction','Fraction with lower fake score',0,1,'jpeg_decline_fraction.png')
    histogram(out)
    for ckpt in ('reproduced','author'):montage(out,ckpt)
    (out/'DONE').write_text('Audited and plotted\n',encoding='utf8')

if __name__=='__main__':main()
