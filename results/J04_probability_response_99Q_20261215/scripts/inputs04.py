from pathlib import Path
import sys,os,time,json,hashlib,io
OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parent
UP=ROOT/'R37_R29_per_detector_d_20261214'
J01=ROOT/'J01_jpeg_quality_trajectory_20261026'
R38=ROOT/'R38_JPEG_transfer_raw_control_20261214'
sys.path.insert(0,str(UP/'scripts'))
from r07_common import CFG,sha,metadata,verified,dump,utc
from shared import sigmoid
from data import configure_torch,frozen_adapter,compress,paths,upstream
from PIL import Image,ImageOps
import numpy as np
import torch
for f,h in metadata(OUT/'code_lock.json')['files'].items():verified(OUT/f,h)
for f in ['scripts/shared.py','scripts/r07_common.py','config.json']:
    verified(UP/f,metadata(UP/'code_lock.json')['files'][f])
DS=dict(chameleon=1000,aiginow=1800,a01=6800)
DETS=dict(dda='DDA',univfd='UnivFD',rine4='RINE',fatformer='FatFormer',c2pclip='C2P-CLIP')
Q5=[95,90,80,60,40]
Q12=list(range(95,39,-5))
def load_rows():
    j=verified(J01/'sample_manifest.jsonl','72170667d9244c1a8edeeabc164d5186795c0a297b252fcf88a98b401783048d')
    a=[json.loads(line) for line in j.open()]
    r=metadata(verified(R38/'samples.json','d219161a208c9b5836ee85dac7cc10f72fc9ba24d7ed918f386e90128a7b73f4'))
    rows={ds:r[ds]['rows'] for ds in ('aiginow','chameleon')}
    rows['a01']=[b for b in a if b['split']=='external']
    for ds,n in DS.items():
        assert len(rows[ds])==len({x['id'] for x in rows[ds]})==n
        assert sum(x['label'] for x in rows[ds])==n//2
    return rows,np.flatnonzero([x['split']=='external' for x in a])
def prepare():
    rows,old_idx=load_rows()
    dump(OUT/'samples.json',rows)
    receipt=dict(manifest_sha256=sha(OUT/'samples.json'),sources={},detectors={})
    refs={}
    for ds in ['chameleon','aiginow']:
        for d in DETS:
            name=f'{ds}_{d}'
            rec=metadata(R38/(name+'.json'))
            assert not rec['failures'] and rec['n']==DS[ds]
            with np.load(verified(R38/(name+'.npz'),rec['sha256'])) as ar:
                refs[name]=ar['z']
                assert ar['z'].shape==(DS[ds],6)
                if ds=='aiginow': assert np.array_equal(ar['index'],[x['index'] for x in rows[ds]])
                else: assert np.all(np.diff(ar['index'])>0)
            receipt['sources'][name]=rec['sha256']
    ids={r['id'] for r in rows['a01']}
    manifest_indices={}
    for d in DETS:
        manifest,_,folder=paths(d,'a01')
        fingerprint=upstream()[d]['datasets']['a01']['manifest_sha256']
        if manifest not in manifest_indices:
            good={}
            with verified(manifest,fingerprint).open() as buf:
                for i,line in enumerate(buf):
                    b=json.loads(line)
                    if b['id'] in ids:good[b['id']]=(i,b)
            chosen=[]
            for a in rows['a01']:
                i,b=good[a['id']]
                assert a['label']==b['label'] and a['generator']==b['generator']
                assert a['original_source_sha256']==b['file_sha256'] and a['analysis_pixel_sha256']==b['aligned_pixel_sha256']
                chosen.append(i)
            manifest_indices[manifest]=chosen
        rec=metadata(folder/'completion.json')
        c=metadata(verified(folder/'contract.json',rec['contract_sha256']))
        assert c.get('manifest_sha256',fingerprint)==fingerprint
        assert rec['features_sha256']==upstream()[d]['datasets']['a01']['features_sha256']
        b=c.get('branches') or ['x']+['J'+str(q) for q in c['qualities']]
        assert b[:13]==['x']+['J'+str(q) for q in Q12]
        z=np.load(verified(folder/'logits.npy',rec['logits_sha256']),mmap_mode='r')[manifest_indices[manifest],:13].copy()
        err=0.
        if d in ('dda','univfd','rine4'):
            folder0=J01/'features'/d
            comp=metadata(folder0/'completion.json')
            prior=np.load(verified(folder0/'logits.npy',comp['logits_sha256']))[old_idx]
            slots=[0]+[Q12.index(q)+1 for q in Q5]
            err=float(np.max(np.abs(prior-z[:,slots])))
            np.testing.assert_allclose(prior,z[:,slots],atol=.002,rtol=.0002)
            z[:,slots]=prior
        refs['a01_'+d]=z
        receipt['detectors'][d]=dict(historical_max_error=err,checkpoint=c['checkpoint_sha256'],manifest=fingerprint,logits=rec['logits_sha256'])
        print('cache',d,err,flush=True)
    assert all(np.isfinite(v).all() for v in refs.values())
    np.savez(OUT/'cached.npz',**refs)
    receipt['cache_sha256']=sha(OUT/'cached.npz')
    dump(OUT/'ready.json',receipt)
def image(ds,r):
    file=Path(r['source_path'])
    raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(r['source_sha256'] if ds=='a01' else r['file_sha256']),r['id']
    with Image.open(io.BytesIO(raw)) as im:
        if ds=='a01': x=im.convert('RGB')
        else:
            full=ImageOps.exif_transpose(im).convert('RGB')
            w,h=full.size
            left,top=r.get('crop_left',(w%8)//2),r.get('crop_top',(h%8)//2)
            x=full.crop((left,top,left+r.get('aligned_width',w-w%8),top+r.get('aligned_height',h-h%8)))
    target=r['analysis_pixel_sha256'] if ds=='a01' else r['aligned_pixel_sha256']
    assert hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()==target,(ds,r['id'])
    return x
