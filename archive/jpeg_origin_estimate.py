#!/usr/bin/env python3
"""Estimate existing JPEG encoder quality from quantization tables (diagnostic only)."""
import csv
import io
import sys
from pathlib import Path
import numpy as np
from PIL import Image, JpegImagePlugin

out=Path(sys.argv[1]);manifest=list(csv.DictReader(open(out/'manifest.csv',newline='',encoding='utf8')))
reference={}
dummy=Image.new('RGB',(16,16),'gray')
for q in range(1,101):
    b=io.BytesIO();dummy.save(b,'JPEG',quality=q,subsampling=2);b.seek(0)
    with Image.open(b) as im:reference[q]=im.quantization
rows=[]
for r in manifest:
    with Image.open(r['source']) as im:
        quant=im.quantization;sampling=JpegImagePlugin.get_sampling(im)
    errors=[]
    for q,ref in reference.items():
        common=set(quant)&set(ref)
        if not common:continue
        err=np.mean([np.mean(np.abs(np.asarray(quant[t],dtype=float)-np.asarray(ref[t],dtype=float))) for t in common])
        errors.append((err,q))
    error,q=min(errors)
    rows.append({'id':r['id'],'group':r['group'],'source':r['source'],'estimated_libjpeg_quality':q,
                 'quant_mae_from_libjpeg':round(float(error),4),'exact_libjpeg_tables':int(error==0),
                 'jpeg_sampling':sampling,'original_bytes':r['bytes']})
with open(out/'original_jpeg_estimate.csv','w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('estimated quality counts')
from collections import Counter
for group in ('Real','SD2.1','SD3.5','FLUX.1'):
    rr=[r for r in rows if r['group']==group]
    print(group,'q',Counter(r['estimated_libjpeg_quality'] for r in rr),'exact',sum(r['exact_libjpeg_tables'] for r in rr),'sampling',Counter(r['jpeg_sampling'] for r in rr))
