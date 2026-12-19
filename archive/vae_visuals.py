#!/usr/bin/env python3
"""Four-branch score figure and paired image examples, saved on server."""
import argparse
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

COLORS={'Real':'#444444','SD2.1':'#1672B5','SD3.5':'#D55E00','FLUX.1':'#009E73'}

def read(path):
    with open(path,newline='',encoding='utf8') as f:return list(csv.DictReader(f))

def font(s):
    try:return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',s)
    except OSError:return ImageFont.load_default()

def chart(out):
    rows=read(out/'four_branch_summary.csv');im=Image.new('RGB',(1400,630),'white');d=ImageDraw.Draw(im)
    d.text((35,15),'DDA fake scores for four paired branches (median)',fill='black',font=font(25))
    labels=['x','J80(x)','R(x)','J80(R(x))']
    for k,ckpt in enumerate(('reproduced','author')):
        x0=80+k*680;x1=x0+600;y0=80;y1=510
        d.rectangle((x0,y0,x1,y1),outline='#555555',width=2)
        d.text((x0+10,y0+8),ckpt,fill='black',font=font(18))
        for tick in (0,.25,.5,.75,1):
            y=y1-tick*(y1-y0)
            d.line((x0,y,x1,y),fill='#e5e5e5',width=1)
            d.text((x0-38,y-8),str(tick),fill='#555555',font=font(13))
        for j,label in enumerate(labels):
            x=x0+50+j*165
            d.text((x-28,y1+10),label,fill='black',font=font(15))
        for g in COLORS:
            r=next(r for r in rows if r['checkpoint']==ckpt and r['group']==g)
            vals=[float(r[key]) for key in ('median_s_x','median_s_jx','median_s_rx','median_s_jrx')]
            pts=[(x0+50+j*165,y1-v*(y1-y0)) for j,v in enumerate(vals)]
            d.line(pts,fill=COLORS[g],width=4)
            for x,y in pts:d.ellipse((x-4,y-4,x+4,y+4),fill=COLORS[g])
        for j,g in enumerate(COLORS):d.text((x0+20+j*140,565),g,fill=COLORS[g],font=font(16))
    im.save(out/'four_branch_scores.png')

def order_curve(out):
    path=out/'dual_order_qscan_summary.csv'
    if not path.exists():return
    rows=read(path);qs=[100,95,90,85,80,75,60,40]
    im=Image.new('RGB',(1400,620),'white');d=ImageDraw.Draw(im)
    d.text((35,15),'Pilot: fixed-q dual order frequency',fill='black',font=font(25))
    for k,ckpt in enumerate(('reproduced','author')):
        x0=80+k*680;x1=x0+600;y0=80;y1=510
        d.rectangle((x0,y0,x1,y1),outline='#555555',width=2)
        d.text((x0+10,y0+8),ckpt,fill='black',font=font(18))
        for tick in (0,.25,.5,.75,1):
            yy=y1-tick*(y1-y0);d.line((x0,yy,x1,yy),fill='#e5e5e5')
            d.text((x0-38,yy-7),str(tick),fill='#555555',font=font(13))
        for q in qs:
            xx=x0+(100-q)/60*(x1-x0);d.text((xx-10,y1+8),str(q),fill='black',font=font(13))
        for g in COLORS:
            rr={int(r['q']):r for r in rows if r['checkpoint']==ckpt and r['group']==g}
            pts=[(x0+(100-q)/60*(x1-x0),y1-float(rr[q]['dual_order_fraction'])*(y1-y0)) for q in qs]
            d.line(pts,fill=COLORS[g],width=4)
            for xx,yy in pts:d.ellipse((xx-3,yy-3,xx+3,yy+3),fill=COLORS[g])
        for j,g in enumerate(COLORS):d.text((x0+20+j*140,565),g,fill=COLORS[g],font=font(16))
    im.save(out/'dual_order_qscan.png')

def examples(out,ckpt):
    rows=read(out/f'four_branch_{ckpt}.csv')
    chosen=[]
    for g in ('Real','SD2.1','SD3.5','FLUX.1'):
        rr=[r for r in rows if r['group']==g]
        ordered=sorted((r for r in rr if r['dual_order']=='1'),key=lambda r:float(r['right_gap']),reverse=True)
        failed=sorted((r for r in rr if r['dual_order']=='0'),key=lambda r:float(r['right_gap']))
        if ordered:chosen.append((g,'order holds',ordered[0]))
        if failed:chosen.append((g,'order fails',failed[0]))
    W,H=1480,80+len(chosen)*245
    im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
    d.text((20,12),f'{ckpt}: x, JPEG, VAE, VAE+JPEG q80',fill='black',font=font(22))
    for i,(g,status,r) in enumerate(chosen):
        y=60+i*245
        for j,key in enumerate(('source','jx_path','rx_path','jrx_path')):
            with Image.open(r[key]) as img:
                rgb=ImageOps.exif_transpose(img).convert('RGB');rgb.thumbnail((310,205))
                im.paste(rgb,(j*335+10,y))
        label=f"{g} {status} | {r['id']} | scores {float(r['s_x']):.3f}, {float(r['s_jx']):.3f}, {float(r['s_rx']):.3f}, {float(r['s_jrx']):.3f} | VAE PSNR {float(r['content_psnr_db']):.1f} dB"
        d.text((15,y+209),label,fill='black',font=font(14))
    im.save(out/f'four_branch_examples_{ckpt}.jpg',quality=90)

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();chart(a.output);order_curve(a.output)
    for ckpt in ('reproduced','author'):examples(a.output,ckpt)

if __name__=='__main__':main()
