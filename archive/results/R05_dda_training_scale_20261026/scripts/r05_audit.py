from r05_common import *
import multiprocessing as mp,collections
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn
from skimage.metrics import structural_similarity
Image.MAX_IMAGE_PIXELS=None
CACHED={}
def inspect(job):
    no,rs=job;p=ROOT/'audit_shards_sampled'/f'{no:05d}.jsonl'
    if p.exists():return len(rs)
    out=[]
    for r0 in rs:
        r=dict(r0)
        try:
            if r['id'] in CACHED and CACHED[r['id']].get('file_sha256')==sha(r['source_path']):
                out.append(dict(CACHED[r['id']]));continue
            r['file_sha256']=sha(r['source_path'])
            with Image.open(r['source_path']) as im:im.verify()
            with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            w,h=rgb.size;aw,ah=w//8*8,h//8*8
            assert aw>0 and ah>0
            l,t=(w-aw)//2,(h-ah)//2
            aligned=rgb.crop((l,t,l+aw,t+ah))
            small=np.asarray(rgb.resize((32,32),Image.Resampling.LANCZOS).convert('L'),float)
            f=dctn(small,type=2,norm='ortho')[:8,:8]
            ph=int(''.join('1' if z else '0' for z in (f>np.median(f.flatten()[1:])).flatten()),2)
            d=np.asarray(rgb.resize((9,8),Image.Resampling.LANCZOS).convert('L'))
            dh=int(''.join('1' if z else '0' for z in (d[:,1:]>d[:,:-1]).flatten()),2)
            r.update(width=w,height=h,aligned_width=aw,aligned_height=ah,crop_left=l,crop_top=t,
                     pixel_sha256=pixel_hash(rgb),aligned_pixel_sha256=pixel_hash(aligned),phash=f'{ph:016x}',dhash=f'{dh:016x}',decode_ok=True,failure='')
        except Exception as e:r.update(decode_ok=False,failure=type(e).__name__+': '+str(e))
        out.append(r)
    write_rows(p,out);return len(rs)
def thumb(r):
    with Image.open(r['source_path']) as im:return np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((64,64),Image.Resampling.LANCZOS),np.float32)
def main():
    global CACHED
    check_lock();start=time.time();source=Path(CONFIG['train_source'])
    if (ROOT/'audit_summary.json').exists():return
    real={p.stem:p for p in (source/'0_real').iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}}
    fake={p.stem:p for p in (source/'1_fake').iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}}
    assert real and fake
    unmatched=sorted(set(real)^set(fake));plan=[]
    paired=set(real)&set(fake)
    # Preselect complete source pairs without using detector/test performance.
    # 10% margin permits content deduplication and overlap exclusions before final caps.
    target=max(int(x) for x in CONFIG['train_targets'])
    needed={'train':math.ceil(target*CONFIG['candidate_margin']/2),'validation':math.ceil(CONFIG['validation_target']*CONFIG['candidate_margin']/2),'calibration':math.ceil(CONFIG['calibration_target']*CONFIG['candidate_margin']/2)}
    counts=collections.Counter();candidates=[]
    for b in sorted(paired,key=lambda g:hashlib.sha256(f"{CONFIG['split_seed']}:{g}".encode()).hexdigest()):
        h=hashlib.sha256(f"{CONFIG['split_seed']}:{b}".encode()).hexdigest();k=int(h[:8],16)%100
        role='validation' if k<10 else 'calibration' if k<20 else 'train'
        if counts[role]<needed[role]:candidates.append(b);counts[role]+=1
        if all(counts[k]>=needed[k] for k in needed):break
    for p in sorted((ROOT/'audit_shards').glob('*.jsonl')):
        for r in rows(p):CACHED[r['id']]=r
    for b in sorted(candidates):
        for lab,files in [(0,real),(1,fake)]:
            sid=f'R05_COCO_{b}_{lab}'
            plan.append(dict(id=sid,base_id=b,label=lab,group='Real' if lab==0 else 'SD2.1',source_path=str(files[b]),vae_seed=int(hashlib.sha256(sid.encode()).hexdigest()[:8],16)))
    dump(ROOT/'source_inventory.json',dict(real_files=len(real),fake_files=len(fake),inventory_paired_groups=len(paired),audited_candidate_groups=len(plan)//2,unmatched=unmatched,source=str(source),sampling='fixed source-pair hash and provisional role; no detector/test performance',scope_change=CONFIG['scope_change']))
    jobs=[(i//SHARD,plan[i:i+SHARD]) for i in range(0,len(plan),SHARD)]
    with mp.get_context('fork').Pool(CONFIG['audit_workers']) as pool:
        done=0
        for n in pool.imap(inspect,jobs):
            done+=n;state('audit_decode',done=done,total=len(plan),seconds=time.time()-start)
            print('AUDIT_DECODE',done,len(plan),round(time.time()-start,1),flush=True)
    rr=[r for p in sorted((ROOT/'audit_shards_sampled').glob('*.jsonl')) for r in rows(p)]
    assert [r['id'] for r in rr]==[r['id'] for r in plan]
    # Source identity (paired COCO id) always groups real and fake together.
    parent={b:b for b in real.keys()&fake.keys()}
    def find(b):
        while parent[b]!=b:parent[b]=parent[parent[b]];b=parent[b]
        return b
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    external=[r for r in rows(A01/'data_manifest.jsonl') if r.get('decode_ok')]
    old=A01/'seen_content.jsonl'
    if old.exists():
        for r in rows(old):
            if not r.get('error') and r.get('pixel_sha256'):external.append(r)
    keys={};parts=[(0,13),(13,13),(26,13),(39,13),(52,12)]
    buckets=collections.defaultdict(list);thumbs={};links=[];exclude=set();failed=set()
    def add(r,kind):
        for f in ['file_sha256','pixel_sha256','aligned_pixel_sha256']:
            if r.get(f):keys.setdefault((f,r[f]),[]).append((kind,r))
        if r.get('phash'):
            ph=int(r['phash'],16)
            for k,(o,bits) in enumerate(parts):buckets[k,(ph>>o)&((1<<bits)-1)].append((kind,r))
    for r in external:add(r,'external')
    candidates_tested=0
    for i,r in enumerate(rr):
        if not r['decode_ok']:failed.add(r['base_id']);continue
        hits={}
        for f in ['file_sha256','pixel_sha256','aligned_pixel_sha256']:
            for kind,t in keys.get((f,r[f]),[]):hits[kind,t.get('source_path',t.get('id'))]=(kind,t,'exact_'+f)
        ph=int(r['phash'],16);dh=int(r['dhash'],16);cand={}
        for k,(o,bits) in enumerate(parts):
            for kind,t in buckets[k,(ph>>o)&((1<<bits)-1)]:
                cand[kind,t.get('source_path',t.get('id'))]=(kind,t)
        rt=None
        for key,(kind,t) in cand.items():
            if key in hits:continue
            if kind=='train' and t['base_id']==r['base_id']:continue
            if bin(ph^int(t['phash'],16)).count('1')>4 or bin(dh^int(t['dhash'],16)).count('1')>4:continue
            if abs((r['width']/r['height'])/(t['width']/t['height'])-1)>.02:continue
            candidates_tested+=1
            if rt is None:rt=thumb(r)
            path=t['source_path']
            if path not in thumbs:thumbs[path]=thumb(t)
            tt=thumbs[path]
            if float(np.sqrt(np.mean((rt-tt)**2)))<=12 and structural_similarity(rt.mean(2),tt.mean(2),data_range=255)>=.98:
                hits[key]=(kind,t,'confirmed_near')
        for kind,t,why in hits.values():
            if kind=='external':exclude.add(r['base_id'])
            else:union(r['base_id'],t['base_id'])
            links.append(dict(id=r['id'],base_id=r['base_id'],other_path=t.get('source_path'),kind=kind,reason=why))
        add(r,'train')
        if i%5000==0:
            state('audit_overlap',done=i,total=len(rr),seconds=time.time()-start,excluded_groups=len(exclude))
            print('AUDIT_OVERLAP',i,len(rr),len(exclude),flush=True)
    badroots={find(b) for b in exclude|failed}
    groups=collections.defaultdict(list)
    for r in rr:
        r['content_group']=find(r['base_id'])
        r['eligible']=r['decode_ok'] and r['content_group'] not in badroots
        r['exclusion_reason']='decode_or_linked_failure' if r['content_group'] in {find(b) for b in failed} else ('external_or_old_development_overlap' if not r['eligible'] else '')
        if r['eligible']:groups[r['content_group']].append(r)
    ranks={g:hashlib.sha256(f"{CONFIG['split_seed']}:{g}".encode()).hexdigest() for g in groups}
    train=[]
    for g,items in groups.items():
        k=int(ranks[g][:8],16)%100;role='validation' if k<10 else 'calibration' if k<20 else 'train'
        for r in items:r['role']=role
        if role=='train':train.append(g)
    train.sort(key=lambda g:ranks[g]);sizes={};chosen=set();count=0;pos=0
    for target in CONFIG['train_targets']:
        limit=float('inf') if target=='all' else target
        while pos<len(train) and count+len(groups[train[pos]])<=limit:
            g=train[pos];chosen.add(g);count+=len(groups[g]);pos+=1
        sizes[str(target)]=dict(images=count,content_groups=len(chosen),group_ids=sorted(chosen))
    retained=set(chosen)
    for role,limit in [('validation',CONFIG['validation_target']),('calibration',CONFIG['calibration_target'])]:
        count=0
        for g in sorted(groups,key=lambda g:ranks[g]):
            if groups[g][0]['role']!=role:continue
            if count+len(groups[g])>limit:break
            retained.add(g);count+=len(groups[g])
    selected=[]
    for r in rr:
        r['selected_for_features']=r['eligible'] and r['content_group'] in retained
        if r['selected_for_features']:r['index']=len(selected);selected.append(r)
    assert len({r['content_group'] for r in selected if r['role']=='validation'})>0
    assert len({r['content_group'] for r in selected if r['role']=='calibration'})>0
    write_rows(ROOT/'audit_manifest.jsonl',rr);write_rows(ROOT/'data_manifest.jsonl',selected);write_rows(ROOT/'overlap_relations.jsonl',links)
    dump(ROOT/'training_subsets.json',sizes)
    counts=collections.Counter(r['role'] for r in selected)
    dump(ROOT/'audit_summary.json',dict(status='COMPLETE',inventory_images=2*len(paired),source_images=len(rr),audited_eligible_images=sum(r['eligible'] for r in rr),eligible_images=len(selected),roles=dict(counts),failed_base_groups=len(failed),overlap_base_groups=len(exclude),excluded_component_groups=len(badroots),near_candidates_confirmed=candidates_tested,seconds=time.time()-start,manifest_sha256=sha(ROOT/'data_manifest.jsonl'),scope_change=CONFIG['scope_change'],limitation='Exact/strict perceptual A01 screening and paired COCO provenance do not prove all semantic independence. Old seen-content checked by exact hashes and source IDs. GenImage/Synthbuster not audited in this rerun.'))
    print('AUDIT_COMPLETE',dict(counts),flush=True)
if __name__=='__main__':main()
