from j01_common import *
import numpy as np
from PIL import Image,ImageOps,features
from concurrent.futures import ProcessPoolExecutor
Image.MAX_IMAGE_PIXELS=None
def pix(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def descript(im):
    grey=np.asarray(im.convert('L').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float64)/255
    fft=np.fft.fft2(grey-grey.mean());power=np.abs(fft)**2
    f=np.fft.fftfreq(256);high=(f[:,None]**2+f[None,:]**2)>=.25**2
    spectral=float(power[high].sum()/max(power.sum(),1e-20))
    dx=np.abs(np.diff(grey,axis=1));dy=np.abs(np.diff(grey,axis=0))
    return float((dx.mean()+dy.mean())/2),spectral
def build(r):
    out=[]
    try:
        assert sha(r['source_path'])==r['source_sha256'],'source file changed'
        with Image.open(r['source_path']) as im:
            fmt=im.format or 'unknown';qt=im.quantization if hasattr(im,'quantization') else None
            ori=im.getexif().get(274,1)
            x=ImageOps.exif_transpose(im).convert('RGB');x.load()
        assert pix(x)==r['analysis_pixel_sha256'],'analysis pixel mismatch'
        texture,hf=descript(x);a=np.asarray(x,dtype=np.float64)
        g=np.asarray(x.convert('L'),dtype=np.float64)
        meta=dict(id=r['id'],split=r['split'],generator=r['generator'],label=r['label'],component_id=r['component_id'],source_format=r.get('original_format',fmt),analysis_file_format=fmt,source_quantization=r.get('original_quantization','') or (hashlib.sha256(json.dumps(qt,sort_keys=True).encode()).hexdigest() if qt else 'not_observed'),source_sampling=r.get('original_sampling','unknown'),width=x.width,height=x.height,texture=texture,high_frequency_ratio=hf,full_prior_encoding_history='unknown',orientation=ori)
        for q in QUALITIES:
            if q==0:p=Path(r['source_path']);im=x
            else:
                p=ROOT/'images'/('Q'+str(q))/r['id'][:2]/(r['id']+'.jpg');p.parent.mkdir(parents=True,exist_ok=True)
                x.save(p,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False)
                with Image.open(p) as opened:im=opened.convert('RGB');im.load()
            b=np.asarray(im,dtype=np.float64);diff=b-a;rmse=float(np.sqrt(np.mean(diff**2)));tex,high=descript(im)
            gg=np.asarray(im.convert('L'),dtype=np.float64);dx=np.abs(np.diff(gg,axis=1));dy=np.abs(np.diff(gg,axis=0))
            boundary=float((dx[:,7::8].mean()+dy[7::8,:].mean())/2) if min(im.size)>8 else float('nan')
            out.append(dict(**meta,q=q,path=str(p),sha256=sha(p),pixel_sha256=pix(im),mae=float(np.abs(diff).mean()),rmse=rmse,psnr=(float('inf') if rmse==0 else float(20*np.log10(255/rmse))),processed_texture=tex,processed_high_frequency_ratio=high,block_boundary_gradient=boundary,success=True,error=''))
    except Exception as e:
        out=[dict(id=r['id'],split=r['split'],generator=r['generator'],label=r['label'],component_id=r['component_id'],q=q,success=False,error=type(e).__name__+': '+str(e)) for q in QUALITIES]
    return out
def main():
    check_lock();start=time.time();status('SAMPLING_AND_ENCODING')
    if (ROOT/'preparation_summary.json').exists():return
    dev=[r for r in readcsv(R00/'feature_manifest.csv') if r['branch']=='x']
    assert len(dev)==2257
    rows=[];devhash=set()
    for r in dev:
        p=Path(r['path']);pixel=r['decoded_pixel_sha256'];devhash.add(pixel)
        rows.append(dict(id='D_'+r['id'],historical_id=r['id'],split='development',generator=r['group'],label=int(r['label']),component_id='DEV_'+r['base_id'],source_path=str(p),source_sha256=r['file_sha256'],analysis_pixel_sha256=pixel,legacy_feature_index=int(r['feature_index']),original_format='',original_quantization='',original_sampling='unknown'))
    valid=None
    for det in DETS:
        a=np.load(A01/'features'/det/'main_valid.npy');valid=a.copy() if valid is None else valid&a
    groups={};excluded=[]
    for line in (A01/'data_manifest.jsonl').open():
        r=json.loads(line)
        if not valid[r['index']]:continue
        if {r['pixel_sha256'],r['aligned_pixel_sha256']}&devhash:
            excluded.append(dict(id=r['id'],reason='exact_development_pixel_overlap'));continue
        groups.setdefault((r['generator'],r['label']),[]).append(r)
    count=[]
    for (gen,label),pool in sorted(groups.items()):
        order=sorted(pool,key=lambda r:(hashlib.sha256(('J01-20261026|'+r['component_id']).encode()).hexdigest(),r['id']))
        chosen=[];seen=set()
        for r in order:
            if r['component_id'] in seen:continue
            seen.add(r['component_id']);chosen.append(r)
            if len(chosen)==200:break
        count.append(dict(generator=gen,label=label,available=len(pool),selected=len(chosen)))
        for r in chosen:
            p=A01/'references/x'/r['aligned_pixel_sha256'][:2]/(r['aligned_pixel_sha256']+'.png')
            rows.append(dict(id=r['id'],historical_id=r['id'],split='external',generator=gen,label=label,component_id=r['component_id'],source_path=str(p),source_sha256=sha(p),analysis_pixel_sha256=r['aligned_pixel_sha256'],a01_index=r['index'],original_format=r['format'],original_quantization=r.get('jpeg_quantization_sha256',''),original_sampling=r.get('jpeg_sampling','unknown'),original_source_sha256=r['file_sha256'],original_source_path=r['source_path']))
    assert len({r['id'] for r in rows})==len(rows)
    f=ROOT/'sample_manifest.jsonl';f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    dump(ROOT/'sample_lock.json',dict(sha256=sha(f),before_new_scores=True,selection='SHA256(J01-20261026|component_id),200 per generator/label',rows=len(rows)))
    writecsv(ROOT/'coverage_planned.csv',count);writecsv(ROOT/'sampling_exclusions.csv',excluded,['id','reason'])
    dump(ROOT/'environment.json',dict(python=sys.version,Pillow=Image.__version__,libjpeg=features.version('jpg'),libjpeg_turbo=features.version('libjpeg_turbo'),qualities=QUALITIES))
    allrows=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,v in enumerate(pool.map(build,rows,chunksize=4)):
            allrows+=v
            if i%200==0:
                dump(ROOT/'prepare_progress.json',dict(source_images_done=i+1,total=len(rows),seconds=time.time()-start));print('ENCODE',i+1,len(rows),flush=True)
    writecsv(ROOT/'image_manifest.csv',allrows)
    dump(ROOT/'preparation_summary.json',dict(status='COMPLETE',source_rows=len(rows),development_rows=len(dev),external_rows=len(rows)-len(dev),view_rows=len(allrows),failed_views=sum(not r['success'] for r in allrows),sample_sha256=sha(f),image_manifest_sha256=sha(ROOT/'image_manifest.csv'),seconds=time.time()-start))
    status('IMAGES_READY');print('PREPARED',len(rows),flush=True)
if __name__=='__main__':main()
