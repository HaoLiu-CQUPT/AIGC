from j02_common import *
from j02_prepare import rgb
from PIL import Image,features
import PIL

def main():
    checklock();start=time.time();records=rows(ROOT/'genimage_manifest.jsonl');proof=[];fail=[];calls=0
    if (ROOT/'images_complete.json').exists():return
    for i,r in enumerate(records):
        dest=ROOT/'images'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        try:
            assert sha(r['source_path'])==r['file_sha256']
            im=rgb(r['source_path']);w,h=im.size;aw=w//8*8;ah=h//8*8;l=(w-aw)//2;t=(h-ah)//2
            aligned=im.crop((l,t,l+aw,t+ah));assert pixelhash(aligned)==r['aligned_pixel_sha256']
            p=dest/'source_0.png';aligned.save(p)
            proof.append(dict(id=r['id'],condition='source',q=0,path=str(p),sha256=sha(p),success=True))
            for q in QS[1:]:
                p=dest/f'source_{q}.jpg';aligned.save(p,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False);calls+=1
                proof.append(dict(id=r['id'],condition='source',q=q,path=str(p),sha256=sha(p),success=True))
            base=rgb(dest/'source_90.jpg')
            proof.append(dict(id=r['id'],condition='common_J90',q=0,path=str(dest/'source_90.jpg'),sha256=sha(dest/'source_90.jpg'),success=True))
            for q in QS[1:]:
                p=dest/f'common_J90_{q}.jpg';base.save(p,'JPEG',quality=q,subsampling=2,optimize=False,progressive=False);calls+=1
                proof.append(dict(id=r['id'],condition='common_J90',q=q,path=str(p),sha256=sha(p),success=True))
        except Exception as e:fail.append(dict(id=r['id'],error=type(e).__name__+': '+str(e)))
        if i%100==0:
            status('ENCODING_GENIMAGE',images_done=i+1,total=len(records),encodes=calls,seconds=time.time()-start);print('IMAGES',i+1,len(records),flush=True)
    assert calls<=CONFIG['max_jpeg_encodes']
    writecsv(ROOT/'image_manifest.csv',proof);writecsv(ROOT/'image_failures.csv',fail,['id','error'])
    dump(ROOT/'images_complete.json',dict(status='COMPLETE',images=len(records),failed=len(fail),jpeg_encodes=calls,Pillow=PIL.__version__,libjpeg=features.version('jpg'),seconds=time.time()-start,manifest_sha256=sha(ROOT/'image_manifest.csv')))

if __name__=='__main__':main()
