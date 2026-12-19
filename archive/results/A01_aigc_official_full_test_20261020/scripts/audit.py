"""All-file ZIP CRC, decode, provenance and scalable content screening on server."""
from common import *
import io, zipfile, shutil, warnings, multiprocessing as mp
from pathlib import PurePosixPath
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin, ImageFile
from scipy.fft import dctn
from skimage.metrics import structural_similarity
Image.MAX_IMAGE_PIXELS=None
ImageFile.LOAD_TRUNCATED_IMAGES=False

def image_meta(data):
    with Image.open(io.BytesIO(data)) as opened:
        opened.verify()
    with Image.open(io.BytesIO(data)) as opened:
        fmt,mode=opened.format,opened.mode
        ori=opened.getexif().get(274,1)
        sampling=JpegImagePlugin.get_sampling(opened) if fmt=='JPEG' else None
        exif_hash=hashlib.sha256(opened.info.get('exif',b'')).hexdigest()
        quant_hash=hashlib.sha256(json.dumps(getattr(opened,'quantization',None),sort_keys=True).encode()).hexdigest()
        native=opened.convert('RGB');native.load()
        rgb=ImageOps.exif_transpose(opened).convert('RGB');rgb.load()
        small=np.asarray(rgb.resize((32,32),Image.Resampling.LANCZOS).convert('L'),dtype=float)
        freq=dctn(small,type=2,norm='ortho')[:8,:8]
        bits=(freq>np.median(freq.flatten()[1:])).flatten()
        ph=int(''.join('1' if x else '0' for x in bits),2)
        dh=np.asarray(rgb.resize((9,8),Image.Resampling.LANCZOS).convert('L'))
        dh=int(''.join('1' if x else '0' for x in (dh[:,1:]>dh[:,:-1]).flatten()),2)
        w,h=rgb.size;nw,nh=w//8*8,h//8*8;left,top=(w-nw)//2,(h-nh)//2
        aligned=rgb.crop((left,top,left+nw,top+nh)) if nw and nh else None
        return {'format':fmt,'mode':mode,'width':w,'height':h,'orientation':ori,
                'exif_sha256':exif_hash,'jpeg_sampling':sampling,'jpeg_quantization_sha256':quant_hash,
                'pixel_sha256':pixel_hash(rgb),'native_RGB_pixel_sha256':pixel_hash(native),
                'aligned_pixel_sha256':pixel_hash(aligned) if aligned else '',
                'aligned_width':nw,'aligned_height':nh,'crop_left':left,'crop_top':top,
                'phash':'%016x'%ph,'dhash':'%016x'%dh,'frames':getattr(opened,'n_frames',1)}

def initialize():
    global ZIP
    ZIP=zipfile.ZipFile(ARCHIVE)

def process(job):
    index,rows=job;target=ROOT/'audit_shards'/('%05d.jsonl'%index)
    if target.exists():return len(rows)
    output=[]
    for row in rows:
        r=dict(row)
        try:
            data=ZIP.read(r['zip_path']) # ZipExtFile checks CRC on complete read.
            r['file_sha256']=hashlib.sha256(data).hexdigest()
            source=ROOT/'source'/r['zip_path'];source.parent.mkdir(parents=True,exist_ok=True)
            if source.exists():assert sha(source)==r['file_sha256']
            else:source.write_bytes(data)
            r['source_path']=str(source)
            with warnings.catch_warnings(record=True) as ww:
                warnings.simplefilter('always');r.update(image_meta(data))
            r['decode_warnings']=[str(x.message) for x in ww]
            r['decode_ok']=True;r['failure']=''
        except Exception as error:
            r['decode_ok']=False;r['failure']=type(error).__name__+': '+str(error)
        output.append(r)
    temp=target.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in output))
    temp.replace(target)
    return len(rows)

def seen_hashes():
    cached=ROOT/'seen_content.jsonl'
    if cached.exists():return [json.loads(x) for x in cached.open()]
    source=ROOT/'inputs/seen_pool_ids.csv'
    assert sha(source)=='d7e73cc683feadbcef10fe631ee1492aae4eceef0fe7c9f93bac2bffca8d986c'
    grouped=defaultdict(list)
    for r in csvread(source):grouped[r['source_path']].append(r)
    # Source manifests are read-only; retain every missing path explicitly.
    def one(pair):
        path,items=pair
        base={'source_path':path,'members':[{k:r[k] for k in ['pool','id','group','label','status']} for r in items],
              'historical_declared_sha256':sorted({r['sha256'] for r in items if r.get('sha256')})}
        try:
            data=Path(path).read_bytes();base['file_sha256']=hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            base['pixel_sha256']=pixel_hash(rgb);base['error']=''
        except Exception as error:base['error']=type(error).__name__
        return base
    import concurrent.futures
    output=[]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for i,base in enumerate(pool.map(one,grouped.items())):
            output.append(base)
            if i%10000==0:print('SEEN_HASH',i,len(grouped),flush=True)
    cached.write_text(''.join(json.dumps(x)+'\n' for x in output))
    return output

def components(rows):
    n=len(rows);parent=list(range(n));by_file={};by_pixel={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    representatives=[];exact=[]
    for i,r in enumerate(rows):
        if not r['decode_ok']:continue
        for field,seen in [('file_sha256',by_file),('pixel_sha256',by_pixel)]:
            key=r[field]
            if key in seen:union(i,seen[key]);exact.append({'id':r['id'],'other_id':rows[seen[key]]['id'],'kind':field})
            else:seen[key]=i
        if by_pixel[r['pixel_sha256']]==i:representatives.append(i)
    # Radius-4 pHash candidates via 5 disjoint bit partitions: at least one partition
    # matches for every pair with <=4 differing bits. Confirm dHash, RGB RMSE and SSIM.
    buckets=defaultdict(list);near=[];candidate_count=0;oversized=0
    partitions=[(0,13),(13,13),(26,13),(39,13),(52,12)]
    for step,i in enumerate(representatives):
        r=rows[i];ph=int(r['phash'],16);dh=int(r['dhash'],16);candidates=set()
        keys=[(k,(ph>>offset)&((1<<bits)-1)) for k,(offset,bits) in enumerate(partitions)]
        for key in keys:
            values=buckets[key]
            if len(values)>10000:oversized+=1
            candidates.update(values[:10000])
        thumb=None
        for j in candidates:
            t=rows[j]
            if bin(ph^int(t['phash'],16)).count('1')>4 or bin(dh^int(t['dhash'],16)).count('1')>4:continue
            if abs((r['width']/r['height'])/(t['width']/t['height'])-1)>.02:continue
            candidate_count+=1
            if thumb is None:
                with Image.open(r['source_path']) as im:thumb=np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)
            with Image.open(t['source_path']) as im:other=np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)
            rmse=float(np.sqrt(np.mean((thumb-other)**2)))
            if rmse>12:continue
            ssim=float(structural_similarity(thumb.mean(2),other.mean(2),data_range=255))
            if ssim>=.98:
                union(i,j);near.append({'id':r['id'],'other_id':t['id'],'RMSE':rmse,'SSIM':ssim})
        for key in keys:buckets[key].append(i)
        if step%10000==0:print('NEAR_SCREEN',step,len(representatives),candidate_count,len(near),flush=True)
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[find(i)].append(i)
    mixed=[]
    for values in groups.values():
        component='C_'+min(rows[i]['id'] for i in values)
        for i in values:rows[i]['component_id']=component
        if len({rows[i]['label'] for i in values})>1:
            mixed.extend({'component_id':component,'id':rows[i]['id'],'generator':rows[i]['generator'],'label':rows[i]['label']} for i in values)
    csvwrite(ROOT/'exact_duplicate_relations.csv',exact,['id','other_id','kind'])
    csvwrite(ROOT/'near_duplicate_relations.csv',near,['id','other_id','RMSE','SSIM'])
    csvwrite(ROOT/'cross_label_components.csv',mixed,['component_id','id','generator','label'])
    return {'components':len(groups),'pixel_unique_valid':len(by_pixel),'file_unique_valid':len(by_file),
            'near_candidates_confirmed_metrics':candidate_count,'near_relations':len(near),
            'oversized_bucket_truncations':oversized,'mixed_label_entries':len(mixed),
            'screen':'pHash<=4 via 5 partitions, dHash<=4, aspect ratio difference<=2%, 64x64 RGB RMSE<=12 and grayscale SSIM>=.98',
            'limitation':'Pixel/perceptual screening does not exhaust semantic near-duplicates; buckets over 10000 candidates are capped and counted.'}

def main():
    start=time.time();ROOT.mkdir(exist_ok=True);(ROOT/'audit_shards').mkdir(exist_ok=True)
    verified=json.loads((DOWNLOAD/'archive_verified.json').read_text())
    assert ARCHIVE.stat().st_size==verified['bytes']
    prior_check=ROOT/'archive_verified.json'
    reusable=(prior_check.exists() and ARCHIVE.stat().st_mtime_ns<=prior_check.stat().st_mtime_ns
              and json.loads(prior_check.read_text()).get('sha256')==verified['sha256'])
    if not reusable:assert sha(ARCHIVE)==verified['sha256']=='44f21174fc6dc4be2090e27b281ca9ad36c155554e8088f9d3300ba5368aeb23'
    dump(ROOT/'archive_verified.json',verified)
    all_entries=[];rows=[];names=set();ids=set()
    with zipfile.ZipFile(ARCHIVE) as z:
        for item in sorted(z.infolist(),key=lambda x:x.filename):
            p=PurePosixPath(item.filename)
            assert item.filename not in names and not p.is_absolute() and '..' not in p.parts and '\\' not in item.filename
            names.add(item.filename)
            row={'zip_path':item.filename,'is_directory':item.is_dir(),'bytes':item.file_size,'compressed_bytes':item.compress_size,'crc32':'%08x'%item.CRC,'compression':item.compress_type}
            all_entries.append(row)
            if item.is_dir():continue
            labs={x for x in p.parts[:-1] if x in ['0_real','1_fake']}
            assert p.parts[0]=='test' and len(labs)==1, 'Ambiguous official file label'
            sid='A01_'+hashlib.sha256(item.filename.encode()).hexdigest();assert sid not in ids;ids.add(sid)
            label=0 if '0_real' in labs else 1
            rows.append({**row,'id':sid,'index':len(rows),'generator':p.parts[1],'label':label,
                         'subcategory':'/'.join(p.parts[2:p.parts.index('0_real' if label==0 else '1_fake')]),
                         'vae_seed':int(hashlib.sha256(sid.encode()).hexdigest()[:8],16)})
    csvwrite(ROOT/'archive_entries.csv',all_entries)
    dump(ROOT/'data_scope_predecode.json',{'entries':len(all_entries),'files':len(rows),'generators':sorted({r['generator'] for r in rows}),
         'archive_SHA256_reverified':True,'counts':dict(Counter(r['generator']+'/'+str(r['label']) for r in rows)),
         'uncompressed_bytes':sum(r['bytes'] for r in rows),'maximum_source_bytes':max(r['bytes'] for r in rows)})
    print('SCOPE_FROZEN_PREDECODE',len(rows),flush=True)
    jobs=[(i//SHARD,rows[i:i+SHARD]) for i in range(0,len(rows),SHARD)]
    done=0
    with mp.get_context('fork').Pool(8,initializer=initialize) as pool:
        for count in pool.imap(process,jobs):
            done+=count;dump(ROOT/'audit_progress.json',{'decoded_attempted':done,'N':len(rows),'seconds':time.time()-start})
            print('DECODE',done,len(rows),flush=True)
    rows=[json.loads(line) for path in sorted((ROOT/'audit_shards').glob('*.jsonl')) for line in path.open()]
    assert len(rows)==len(ids) and [r['index'] for r in rows]==list(range(len(rows)))
    comp=components(rows)
    seen=seen_hashes();file_map=defaultdict(list);pixel_map=defaultdict(list)
    for s in seen:
        for declared in s.get('historical_declared_sha256',[]):file_map[declared].extend(s['members'])
        if not s.get('error'):
            file_map[s['file_sha256']].extend(s['members']);pixel_map[s['pixel_sha256']].extend(s['members'])
    pilot={r['zip_path']:r for r in csvread(RESULTS/'aigc_classic_20261010/selection.csv')}
    overlaps=[]
    for r in rows:
        r['historical_1600']=r['zip_path'] in pilot
        if r['historical_1600']:assert r.get('file_sha256')==pilot[r['zip_path']]['sha256']
        matches=file_map.get(r.get('file_sha256'),[])+pixel_map.get(r.get('pixel_sha256'),[])
        r['seen_pools']=sorted({m['pool'] for m in matches})
        for m in {json.dumps(m,sort_keys=True):m for m in matches}.values():
            overlaps.append({'id':r['id'],'seen_id':m['id'],**{k:v for k,v in m.items() if k!='id'}})
    (ROOT/'data_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    csvwrite(ROOT/'historical_overlap.csv',overlaps,['id','seen_id','pool','group','label','status'])
    failures=[{k:r.get(k,'') for k in ['id','zip_path','generator','label','failure']} for r in rows if not r['decode_ok']]
    csvwrite(ROOT/'decode_failures.csv',failures,['id','zip_path','generator','label','failure'])
    summary={'status':'COMPLETE','N_entries':len(rows),'valid_images':sum(r['decode_ok'] for r in rows),'decode_failures':len(failures),
             'generator_label_counts':dict(Counter(r['generator']+'/'+str(r['label']) for r in rows)),
             'historical_1600_count':sum(r['historical_1600'] for r in rows),'seen_sources':len(seen),'seen_missing':sum(bool(s.get('error')) for s in seen),
             **comp,'data_manifest_sha256':sha(ROOT/'data_manifest.jsonl'),'seconds':time.time()-start,
             'references_generated':0,'test_performance_computed':False}
    dump(ROOT/'audit_summary.json',summary);print('AUDIT_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':main()
