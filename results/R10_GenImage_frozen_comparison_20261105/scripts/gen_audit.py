"""Content-only audit, with no detector scores or model selection."""
from r07_common import *
import collections,concurrent.futures
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn
Image.MAX_IMAGE_PIXELS=None
PARTS=[(0,13),(13,13),(26,13),(39,13),(52,12)]

def phash(im):
    f=dctn(np.asarray(im.resize((32,32),Image.Resampling.LANCZOS).convert('L'),float),type=2,norm='ortho')[:8,:8]
    ph=int(''.join('1' if z else '0' for z in (f>np.median(f.flatten()[1:])).flatten()),2)
    a=np.asarray(im.resize((9,8),Image.Resampling.LANCZOS).convert('L'));dh=int(''.join('1' if z else '0' for z in (a[:,1:]>a[:,:-1]).flatten()),2)
    return f'{ph:016x}',f'{dh:016x}'

def pixel(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def inspect(job):
    r=dict(job)
    try:
        assert sha(r['source_path'])==r['file_sha256'],'integrity source file changed'
        with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
        w,h=rgb.size;aw,ah=w//8*8,h//8*8;l,t=(w-aw)//2,(h-ah)//2;assert min(aw,ah)>0
        aligned=rgb.crop((l,t,l+aw,t+ah));ph,dh=phash(rgb)
        r.update(width=w,height=h,aligned_width=aw,aligned_height=ah,crop_left=l,crop_top=t,pixel_sha256=pixel(rgb),aligned_pixel_sha256=pixel(aligned),phash=ph,dhash=dh,decode_ok=True)
    except Exception as e:r.update(decode_ok=False,failure=repr(e))
    return r

def write(p,rs):Path(p).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8')

def main():
    lock();start=time.time()
    if (ROOT/'audit_summary.json').exists():
        meta=json.loads((ROOT/'sample_lock.json').read_text());assert sha(ROOT/'data_manifest.jsonl')==meta['manifest_sha256'];return
    evidence=Path(CFG['integrity_audit'])/'files.jsonl';entries=rows(evidence);assert len(entries)==100000
    jobs=[];base=Path(CFG['genimage'])/'extracted'
    for e in sorted(entries,key=lambda e:e['path']):
        assert e.get('decode_ok') and e.get('crc_ok') and e.get('size_ok')
        parts=Path(e['path']).parts;assert len(parts)==4 and parts[0]=='test' and parts[2] in ['ai','nature']
        sid='G_'+hashlib.sha256('/'.join(parts[1:]).encode()).hexdigest()
        jobs.append(dict(id=sid,index=len(jobs),generator=parts[1],label=int(parts[2]=='ai'),source_path=str(base/e['path']),file_sha256=e['sha256'],vae_seed=int(hashlib.sha256(sid.encode()).hexdigest()[:8],16)))
    assert len({r['generator'] for r in jobs})==8
    sharddir=ROOT/'audit_shards';sharddir.mkdir(exist_ok=True);rr=[]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for off in range(0,len(jobs),256):
            p=sharddir/f'{off//256:05d}.jsonl'
            if p.exists():part=rows(p);assert [r['id'] for r in part]==[r['id'] for r in jobs[off:off+256]]
            else:part=list(pool.map(inspect,jobs[off:off+256]));write(p,part)
            rr.extend(part);dump(ROOT/'audit_progress.json',dict(stage='DECODE_AND_HASH',done=len(rr),total=len(jobs),seconds=time.time()-start))
            if off%4096==0:print('AUDIT_DECODE',len(rr),len(jobs),flush=True)
    assert all(r['decode_ok'] for r in rr),'new decode failures: investigate changed source before locking'
    refpaths=[(SOURCE/'audit_manifest.jsonl','DDA_development'),(A01/'seen_content.jsonl','DDA_old_development'),(A01/'data_manifest.jsonl','A01')]
    refs=[];dependencies={str(evidence):sha(evidence)}
    a01_rows=rows(A01/'data_manifest.jsonl');a01_by_file={r['file_sha256']:r for r in a01_rows if r.get('decode_ok')}
    legacy_cache_path=ROOT/'legacy_reference_audit_cache.jsonl';legacy_cache={}
    if legacy_cache_path.exists():
        for item in rows(legacy_cache_path):legacy_cache[item['cache_key']]=item['record']
    for p,kind in refpaths:
        assert p.exists(),p;dependencies[str(p)]=sha(p)
        for r in (a01_rows if kind=='A01' else rows(p)):
            if r.get('decode_ok',bool(r.get('pixel_sha256'))) and not r.get('error'):
                actual_kind=kind
                if kind=='DDA_old_development':
                    # This is a mixed legacy seen-content ledger, not a development
                    # manifest. Preserve the original membership/usage distinction.
                    members=r.get('members',[])
                    actual_kind='DDA_old_development' if any(m.get('status')=='development_seen' for m in members) else 'A01' if any(m.get('pool')=='AIGC_fixed_sample_including_ProGAN' for m in members) else 'legacy_retrospective_seen'
                    original_path=r['source_path'];source_path=Path(original_path)
                    if not source_path.is_absolute():source_path=A01/source_path
                    r=dict(r,source_path=str(source_path),legacy_original_path=original_path)
                    if r['file_sha256'] in a01_by_file:
                        known=a01_by_file[r['file_sha256']]
                        r=dict(known,members=members,legacy_original_path=original_path)
                    elif actual_kind=='DDA_old_development' and not r.get('phash'):
                        key=hashlib.sha256((str(source_path)+':'+r['file_sha256']).encode()).hexdigest()
                        if key in legacy_cache:r=dict(legacy_cache[key])
                        else:
                            r=inspect(r);assert r.get('decode_ok'),('old development unreadable',r)
                            with legacy_cache_path.open('a',encoding='utf-8') as handle:handle.write(json.dumps(dict(cache_key=key,record=r),ensure_ascii=False)+'\n')
                    elif actual_kind=='A01' and not r.get('phash'):
                        r=inspect(r);assert r.get('decode_ok'),('old A01 input unreadable',r)
                    # Other retrospective test pools retain their known exact hashes;
                    # their unavailable perceptual metadata is explicitly reported.
                refs.append(dict(r,reference_kind=actual_kind))
    j02=ROOT.parent/'J02_score_conditioned_jpeg_20261027'
    seen=set()
    for p in [j02/'data_manifest.jsonl',j02/'genimage_manifest.jsonl',j02/'sample_manifest.jsonl']:
        if p.exists():
            dependencies[str(p)]=sha(p)
            for r in rows(p):
                if '/GenImage/' in r.get('source_path','') or r.get('dataset')=='GenImage':seen.add(r['source_path'])
    assert seen,'could not locate the previously seen J02/J03 GenImage subset'
    parent=list(range(len(rr)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        i,j=find(i),find(j)
        if i!=j:parent[max(i,j)]=min(i,j)
    keys=collections.defaultdict(list);buckets=collections.defaultdict(list);allrefs=[]
    def add(r,kind,index=None):
        k=len(allrefs);allrefs.append((r,kind,index))
        for f in ['file_sha256','pixel_sha256','aligned_pixel_sha256']:
            if r.get(f):keys[f,r[f]].append(k)
        if r.get('phash') and r.get('dhash'):
            p=int(r['phash'],16)
            for n,(off,bits) in enumerate(PARTS):buckets[n,(p>>off)&((1<<bits)-1)].append(k)
    for r in refs:add(r,r['reference_kind'])
    relations=ROOT/'overlap_relations.jsonl';flags=[set() for _ in rr];nearcount=0
    with relations.open('w',encoding='utf-8') as output:
        for i,r in enumerate(rr):
            hits={}
            for f in ['file_sha256','pixel_sha256','aligned_pixel_sha256']:
                for j in keys.get((f,r[f]),[]):hits[j]='exact_'+f
            ph,dh=int(r['phash'],16),int(r['dhash'],16);cand=set()
            for n,(off,bits) in enumerate(PARTS):cand.update(buckets.get((n,(ph>>off)&((1<<bits)-1)),[]))
            for j in cand:
                if j in hits:continue
                t,kind,_=allrefs[j]
                if bin(ph^int(t['phash'],16)).count('1')>4 or bin(dh^int(t['dhash'],16)).count('1')>4:continue
                if t.get('width') and abs((r['width']/r['height'])/(t['width']/t['height'])-1)>.02:continue
                hits[j]='conservative_perceptual_candidate';nearcount+=1
            for j,reason in hits.items():
                t,kind,ix=allrefs[j]
                if kind=='within_GenImage':union(i,ix)
                elif kind.startswith('DDA'):flags[i].add('DDA_development_overlap')
                elif kind=='A01':flags[i].add('A01_any_overlap');flags[i].add('A01_exact_overlap' if reason.startswith('exact') else 'A01_near_candidate')
                elif kind=='legacy_retrospective_seen':flags[i].add('legacy_retrospective_exact_seen')
                output.write(json.dumps(dict(index=i,id=r['id'],other_path=t.get('source_path'),kind=kind,reason=reason))+'\n')
            if r['source_path'] in seen:flags[i].add('previous_J02_J03_seen')
            add(r,'within_GenImage',i)
            if i%2000==0:
                dump(ROOT/'audit_progress.json',dict(stage='CONTENT_OVERLAP',done=i,total=len(rr),seconds=time.time()-start,near_candidates=nearcount));print('AUDIT_OVERLAP',i,len(rr),flush=True)
    groupflags=collections.defaultdict(set)
    for i,f in enumerate(flags):groupflags[find(i)].update(f)
    masks={k:np.ones(len(rr),bool) for k in CFG['evaluation_scopes']}
    for i,r in enumerate(rr):
        r['component_id']='C_'+rr[find(i)]['id'];f=groupflags[find(i)];r['overlap_flags']=sorted(f)
        masks['dda_development_disjoint'][i]='DDA_development_overlap' not in f
        masks['a01_exact_unseen_diagnostic'][i]='DDA_development_overlap' not in f and 'A01_exact_overlap' not in f and 'previous_J02_J03_seen' not in f
    (ROOT/'scope_masks').mkdir(exist_ok=True)
    for key,mask in masks.items():np.save(ROOT/'scope_masks'/f'{key}.npy',mask)
    write(ROOT/'data_manifest.jsonl',rr)
    coverage=[]
    for scope,mask in masks.items():
        for g in sorted({r['generator'] for r in rr}):
            ix=[i for i,r in enumerate(rr) if r['generator']==g];labs=collections.Counter(rr[i]['label'] for i in ix if mask[i]);coverage.append(dict(scope=scope,generator=g,total=len(ix),valid=int(mask[ix].sum()),real_n=labs[0],fake_n=labs[1]))
    import pandas as pd
    pd.DataFrame(coverage).to_csv(ROOT/'audit_coverage.csv',index=False)
    dump(ROOT/'sample_lock.json',dict(status='LOCKED',manifest_sha256=sha(ROOT/'data_manifest.jsonl'),rows=len(rr),dependencies=dependencies,scope_mask_sha256={k:sha(ROOT/'scope_masks'/f'{k}.npy') for k in masks},model_selection_reads=False))
    dump(ROOT/'audit_summary.json',dict(status='COMPLETE',total=len(rr),generators=8,real_n=50000,fake_n=50000,content_components=len(groupflags),reference_counts=dict(collections.Counter(k for _,k,_ in allrefs[:len(refs)])),overlap_flag_counts={key:sum(key in groupflags[find(i)] for i in range(len(rr))) for key in ['DDA_development_overlap','A01_exact_overlap','A01_near_candidate','previous_J02_J03_seen','legacy_retrospective_exact_seen']},scope_counts={k:int(v.sum()) for k,v in masks.items()},near_candidates=nearcount,seconds=time.time()-start,scope='exact and conservative phash/dhash<=4 candidates; mixed legacy ledger classified by original member status; non-development retrospective pools checked for exact hashes only; unknown semantic and pretrained overlaps remain'))
    print('AUDIT_COMPLETE',len(rr),{k:int(v.sum()) for k,v in masks.items()},flush=True)
if __name__=='__main__':main()
