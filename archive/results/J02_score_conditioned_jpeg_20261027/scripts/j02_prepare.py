from j02_common import *
import numpy as np
from PIL import Image,ImageOps,JpegImagePlugin,features
from scipy.fft import dctn
from skimage.metrics import structural_similarity
from collections import defaultdict,Counter
Image.MAX_IMAGE_PIXELS=None

def rgb(path):
    with Image.open(path) as im:
        r=ImageOps.exif_transpose(im).convert('RGB');r.load()
    return r

def inspect(path):
    path=Path(path);r=dict(source_path=str(path),file_sha256=sha(path))
    with Image.open(path) as im:
        r.update(format=im.format,source_quantization=hashlib.sha256(json.dumps(getattr(im,'quantization',None),sort_keys=True).encode()).hexdigest(),source_sampling=JpegImagePlugin.get_sampling(im) if im.format=='JPEG' else 'none')
    im=rgb(path);w,h=im.size;aw=w//8*8;ah=h//8*8;l=(w-aw)//2;t=(h-ah)//2
    assert min(aw,ah)>0;aligned=im.crop((l,t,l+aw,t+ah))
    small=np.asarray(im.resize((32,32),Image.Resampling.LANCZOS).convert('L'),float);f=dctn(small,type=2,norm='ortho')[:8,:8]
    ph=int(''.join('1' if z else '0' for z in (f>np.median(f.flatten()[1:])).flatten()),2)
    d=np.asarray(im.resize((9,8),Image.Resampling.LANCZOS).convert('L'));dh=int(''.join('1' if z else '0' for z in (d[:,1:]>d[:,:-1]).flatten()),2)
    tex=np.asarray(aligned.convert('L'),float)/255;texture=float((np.abs(np.diff(tex,axis=0)).mean()+np.abs(np.diff(tex,axis=1)).mean())/2)
    r.update(width=w,height=h,aligned_width=aw,aligned_height=ah,pixel_sha256=pixelhash(im),aligned_pixel_sha256=pixelhash(aligned),phash=f'{ph:016x}',dhash=f'{dh:016x}',texture=texture)
    return r

def main():
    checklock();assert (ROOT/'fit_freeze.json').exists();start=time.time();status('AUDIT_GENIMAGE')
    existing=ROOT/'sample_lock.json'
    if existing.exists():
        for p,h in json.loads(existing.read_text())['files'].items():assert sha(ROOT/p)==h
        return
    jrows=rows(J01/'sample_manifest.jsonl');dev=[];fail=[]
    for r in jrows:
        if r['split']=='development':
            try:dev.append(dict(inspect(r['source_path']),id=r['id'],reference_kind='old_DDA_development'))
            except Exception as e:fail.append(dict(id=r['id'],path=r['source_path'],stage='old_dev_audit',error=str(e)))
    assert not fail,'old development source audit incomplete'
    r05=[dict(r,reference_kind='R05_candidate_development') for r in rows(R05/'audit_manifest.jsonl') if r.get('decode_ok')]
    a01=[dict(r,reference_kind='A01_external') for r in rows(A01/'data_manifest.jsonl') if r.get('decode_ok')]
    refs=dev+r05+a01;keys={};buckets=defaultdict(set);parts=[(0,13),(13,13),(26,13),(39,13),(52,12)]
    for i,r in enumerate(refs):
        for f in ['file_sha256','pixel_sha256','aligned_pixel_sha256']:
            if r.get(f):keys.setdefault((f,r[f]),[]).append(i)
        if r.get('phash'):
            ph=int(r['phash'],16)
            for k,(o,b) in enumerate(parts):buckets[k,(ph>>o)&((1<<b)-1)].add(i)
    thumbs={};auditcache={};links=[];selected=[];coverage=[];screened=[]
    def thumb(r):
        path=r['source_path']
        if path not in thumbs:thumbs[path]=np.asarray(rgb(path).resize((64,64),Image.Resampling.LANCZOS),np.float32)
        return thumbs[path]
    def matches(r):
        hits={};cand=set();ph=int(r['phash'],16);dh=int(r['dhash'],16)
        for f in ['file_sha256','pixel_sha256','aligned_pixel_sha256']:
            for idx in keys.get((f,r[f]),[]):hits[idx]='exact_'+f
        for k,(o,b) in enumerate(parts):cand.update(buckets[k,(ph>>o)&((1<<b)-1)])
        for idx in cand:
            if idx in hits:continue
            t=refs[idx]
            if bin(ph^int(t['phash'],16)).count('1')>4 or bin(dh^int(t['dhash'],16)).count('1')>4:continue
            if abs((r['width']/r['height'])/(t['width']/t['height'])-1)>.02:continue
            rt=thumb(r);tt=thumb(t)
            if float(np.sqrt(np.mean((rt-tt)**2)))<=12 and structural_similarity(rt.mean(2),tt.mean(2),data_range=255)>=.98:hits[idx]='confirmed_near'
        return [(refs[i],why) for i,why in hits.items()]
    base=Path('/srv/aigc/GenImage/extracted/test')
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():continue
        for lab,sub in [(0,'nature'),(1,'ai')]:
            files=sorted((p for p in (folder/sub).rglob('*') if p.is_file()),key=lambda p:hashlib.sha256(('J02-20261027|'+str(lab)+'|'+p.name).encode()).hexdigest())
            n=0;checked=0;excluded=0;localpixels=set()
            for p in files:
                if n>=CONFIG['target_per_class_generator']:break
                checked+=1
                try:
                    if str(p) not in auditcache:auditcache[str(p)]=inspect(p)
                    m=dict(auditcache[str(p)]);found=matches(m)
                    blocked=any(t['reference_kind']!='A01_external' for t,_ in found)
                    duplicate=m['pixel_sha256'] in localpixels
                    for t,why in found:links.append(dict(path=str(p),other_path=t['source_path'],reference_kind=t['reference_kind'],reason=why,excluded=blocked))
                    screened.append(dict(path=str(p),generator=folder.name,label=lab,excluded_development=blocked,duplicate_within_cell=duplicate,A01_overlap=any(t['reference_kind']=='A01_external' for t,_ in found)))
                    if blocked or duplicate:excluded+=1;continue
                    m.update(id='G_'+hashlib.sha256(str(p.relative_to(base)).encode()).hexdigest(),generator=folder.name,label=lab,split='external',dataset='GenImage',component_id='G_'+m['pixel_sha256'],A01_overlap=any(t['reference_kind']=='A01_external' for t,_ in found))
                    selected.append(m);localpixels.add(m['pixel_sha256']);n+=1
                except (AssertionError,AttributeError,TypeError,KeyError):raise
                except Exception as e:fail.append(dict(path=str(p),stage='genimage_audit',error=type(e).__name__+': '+str(e)))
            coverage.append(dict(generator=folder.name,label=lab,target=CONFIG['target_per_class_generator'],selected=n,checked=checked,development_or_within_cell_excluded=excluded,available_files=len(files)))
            print('AUDIT_CELL',folder.name,lab,n,checked,flush=True)
            status('AUDIT_GENIMAGE',cells=len(coverage),selected=len(selected),seconds=time.time()-start)
    # Group selected exact and conservative near-duplicates across generator cells/classes.
    parent=list(range(len(selected)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(selected):
        ph=int(r['phash'],16);dh=int(r['dhash'],16)
        for j,t in enumerate(selected[:i]):
            exact=r['pixel_sha256']==t['pixel_sha256'] or r['aligned_pixel_sha256']==t['aligned_pixel_sha256']
            near=False
            if not exact and bin(ph^int(t['phash'],16)).count('1')<=4 and bin(dh^int(t['dhash'],16)).count('1')<=4 and abs((r['width']/r['height'])/(t['width']/t['height'])-1)<=.02:
                a,b=thumb(r),thumb(t);near=np.sqrt(np.mean((a-b)**2))<=12 and structural_similarity(a.mean(2),b.mean(2),data_range=255)>=.98
            if exact or near:
                ra,rb=find(i),find(j);parent[max(ra,rb)]=min(ra,rb)
                links.append(dict(path=r['source_path'],other_path=t['source_path'],reference_kind='GenImage_selected',reason='exact' if exact else 'confirmed_near',excluded=False))
    for i,r in enumerate(selected):r['component_id']='G_'+selected[find(i)]['pixel_sha256']
    overlap_components={r['component_id'] for r in selected if r['A01_overlap']}
    for r in selected:r['A01_overlap']=r['component_id'] in overlap_components
    writejsonl(ROOT/'genimage_manifest.jsonl',selected);writecsv(ROOT/'audit_coverage.csv',coverage);writecsv(ROOT/'audit_overlap_relations.csv',links);writecsv(ROOT/'audit_candidates.csv',screened);writecsv(ROOT/'audit_failures.csv',fail,['id','path','stage','error'])
    dump(ROOT/'audit_summary.json',dict(selected_images=len(selected),unique_components=len(set(r['component_id'] for r in selected)),reference_old_dev=len(dev),reference_R05=len(r05),reference_A01=len(a01),A01_overlap_entries=sum(r['A01_overlap'] for r in selected),failures=len(fail),seconds=time.time()-start,scope='sampled GenImage vs enumerated DDA development pools and all A01; unknown semantic duplicates remain'))
    files=['genimage_manifest.jsonl','audit_coverage.csv','audit_overlap_relations.csv','audit_candidates.csv','audit_failures.csv']
    dump(existing,dict(status='LOCKED_BEFORE_INFERENCE',files={p:sha(ROOT/p) for p in files},fit_freeze_sha256=sha(ROOT/'fit_freeze.json')))
    print('SAMPLE_LOCKED',len(selected),flush=True)

if __name__=='__main__':main()
