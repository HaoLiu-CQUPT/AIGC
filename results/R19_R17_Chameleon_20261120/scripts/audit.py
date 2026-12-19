"""Validate the supplied archive and exclude known training overlap and duplicate samples."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from inputs import ARCHIVE, read, verified
from r07_common import A01, CFG, ROOT, SOURCE, dump, lock, sha

BUCKETS = ((0,13),(13,13),(26,13),(39,13),(52,12))
LABELS = {'0_real':0,'1_fake':1}


def jsonl(path, items):
    temp = path.with_suffix('.incoming')
    with temp.open('w',encoding='utf-8') as file:
        for row in items:
            file.write(json.dumps(row,ensure_ascii=False)+'\n')
    temp.replace(path)


def pixel(image):
    return hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()


def perceptual(image):
    lo = np.asarray(image.resize((32,32),Image.Resampling.LANCZOS).convert('L'),float)
    coef = dctn(lo,type=2,norm='ortho')[:8,:8]
    small = np.asarray(image.resize((9,8),Image.Resampling.LANCZOS).convert('L'))
    p = np.packbits(coef.ravel()>np.median(coef.ravel()[1:])).tobytes().hex()
    d = np.packbits((small[:,1:]>small[:,:-1]).ravel()).tobytes().hex()
    return p,d


def inspect(archive,member):
    label = LABELS[PurePosixPath(member.filename).parts[2]]
    uid = 'C_'+hashlib.sha256(member.filename.encode()).hexdigest()
    destination = ROOT/'images'/f'{uid}.jpg'
    item = dict(id=uid,label=label,member=member.filename,source_path=str(destination))
    try:
        binary = archive.read(member)
        assert len(binary)==member.file_size
        with Image.open(io.BytesIO(binary)) as image:
            format_name = image.format
            rgb = ImageOps.exif_transpose(image).convert('RGB')
        w,h = rgb.size
        aw,ah = w//8*8,h//8*8
        if min(aw,ah)==0:
            raise ValueError('image too small for eight-pixel alignment')
        l,t = (w-aw)//2,(h-ah)//2
        aligned = rgb.crop((l,t,l+aw,t+ah))
        p,d = perceptual(rgb)
        destination.write_bytes(binary)
        item.update(file_sha256=hashlib.sha256(binary).hexdigest(),pixel_sha256=pixel(rgb),
                    aligned_pixel_sha256=pixel(aligned),phash=p,dhash=d,width=w,height=h,
                    aligned_width=aw,aligned_height=ah,crop_left=l,crop_top=t,
                    format=format_name,decode_ok=True)
    except (OSError,ValueError,Image.DecompressionBombError,zipfile.BadZipFile) as error:
        item.update(decode_ok=False,failure=repr(error))
    return item


def indexed_refs():
    r10 = ROOT.with_name('R10_GenImage_frozen_comparison_20261105')
    r15 = Path(CFG['r15'])
    paths = {
        SOURCE/'audit_manifest.jsonl':'DDA_development',
        A01/'seen_content.jsonl':'legacy',
        r10/'legacy_reference_audit_cache.jsonl':'legacy_cache',
        A01/'data_manifest.jsonl':'A01',
        r10/'data_manifest.jsonl':'GenImage',
        r15/'data_manifest.jsonl':'Synthbuster',
        ROOT.with_name('J02_score_conditioned_jpeg_20261027')/'genimage_manifest.jsonl':'J02_J03',
    }
    refs, exact, buckets = [], defaultdict(list), defaultdict(list)
    for path, kind in paths.items():
        with path.open(encoding='utf-8') as file:
            for line in file:
                row = json.loads(line)
                group = kind
                if kind=='legacy_cache':
                    row = row['record']
                if kind.startswith('legacy'):
                    members = row.get('members',[])
                    if any(m.get('status')=='development_seen' for m in members):
                        group = 'DDA_old_development'
                    elif any(m.get('pool')=='AIGC_fixed_sample_including_ProGAN' for m in members):
                        group = 'A01'
                    else:
                        group = 'legacy_retrospective'
                if row.get('error') or not row.get('decode_ok',True):
                    continue
                ph = int(row['phash'],16) if row.get('phash') else None
                dh = int(row['dhash'],16) if row.get('dhash') else None
                ratio = row['width']/row['height'] if row.get('width') and row.get('height') else None
                j = len(refs)
                refs.append((group,ph,dh,ratio,row.get('id') or row.get('source_path')))
                for field in ('file_sha256','pixel_sha256','aligned_pixel_sha256'):
                    if row.get(field):
                        exact[field=='file_sha256',row[field]].append(j)
                if ph is not None and dh is not None:
                    for n,(lo,width) in enumerate(BUCKETS):
                        buckets[n,(ph>>lo)&((1<<width)-1)].append(j)
    return refs,exact,buckets,{str(p):sha(p) for p in paths}


def overlap(items):
    refs,exact,buckets,dependencies = indexed_refs()
    relations = []
    for index,item in enumerate(items):
        if not item['decode_ok']:
            continue
        hits = {}
        for field in ('file_sha256','pixel_sha256','aligned_pixel_sha256'):
            for j in exact.get((field=='file_sha256',item[field]),()):
                hits.setdefault(j,'exact_'+field)
        ph,dh = int(item['phash'],16),int(item['dhash'],16)
        ratio = item['width']/item['height']
        candidates = set()
        for n,(lo,width) in enumerate(BUCKETS):
            candidates.update(buckets.get((n,(ph>>lo)&((1<<width)-1)),()))
        for j in candidates.difference(hits):
            _,p,d,ref_ratio,_ = refs[j]
            if ref_ratio and abs(ratio/ref_ratio-1)>.02:
                continue
            if bin(ph^p).count('1')<=4 and bin(dh^d).count('1')<=4:
                hits[j] = 'conservative_perceptual_candidate'
        item['overlap_flags'] = sorted({refs[j][0] for j in hits})
        for j,reason in sorted(hits.items()):
            kind,_,_,_,reference = refs[j]
            relations.append(dict(id=item['id'],label=item['label'],pool=kind,match=reason,reference=reference))
        if index%2048==0:
            dump(ROOT/'audit_progress.json',dict(stage='OVERLAP',done=index+1,total=len(items)))
    return relations,dependencies,Counter(kind for kind,*_ in refs)


def exact_duplicates(items):
    parents = list(range(len(items)))
    owner = {}

    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i

    for i,row in enumerate(items):
        if not row['decode_ok']:
            continue
        for field in ('file_sha256','pixel_sha256','aligned_pixel_sha256'):
            key = field=='file_sha256',row[field]
            j = owner.setdefault(key,i)
            ra,rb = root(i),root(j)
            parents[max(ra,rb)] = min(ra,rb)
    groups = defaultdict(list)
    for i,item in enumerate(items):
        if item['decode_ok']:
            groups[root(i)].append(item)
    for rows in groups.values():
        if len({r['label'] for r in rows})>1:
            for item in rows:
                item['exclusion'] = 'cross_label_exact_duplicate'
        else:
            for item in rows[1:]:
                item['exclusion'] = 'same_label_exact_duplicate'
    return sum(len(group)>1 for group in groups.values())


def main():
    lock()
    digest = ARCHIVE.with_suffix('.zip.sha256').read_text().strip()
    verified(ARCHIVE,digest)
    (ROOT/'images').mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as zip_file:
        members = sorted((f for f in zip_file.infolist() if not f.is_dir()),key=lambda f:f.filename)
        assert len(members)==len({f.filename for f in members})==26033
        for member in members:
            parts = PurePosixPath(member.filename).parts
            assert len(parts)==4 and parts[:2]==('Chameleon','test') and parts[2] in LABELS and parts[3].endswith('.jpg')
            assert '\\' not in member.filename and '..' not in parts
        items = []
        with ThreadPoolExecutor(12) as pool:
            for off in range(0,len(members),384):
                items.extend(pool.map(lambda member:inspect(zip_file,member),members[off:off+384]))
                dump(ROOT/'audit_progress.json',dict(stage='ARCHIVE_VALIDATION',done=len(items),total=len(members)))
    assert Counter(r['label'] for r in items)=={0:14863,1:11170}
    duplicates = exact_duplicates(items)
    relations,deps,coverage = overlap(items)
    eligible = []
    for row in items:
        if not row['decode_ok']:
            row['exclusion'] = 'decode_failure'
        elif any(x.startswith('DDA') for x in row['overlap_flags']):
            row['exclusion'] = 'known_or_candidate_dda_overlap'
        if 'exclusion' not in row:
            eligible.append(row)
    jsonl(ROOT/'data_manifest.jsonl',eligible)
    jsonl(ROOT/'input_exclusions.jsonl',(row for row in items if 'exclusion' in row))
    jsonl(ROOT/'overlap_relations.jsonl',relations)
    labels = Counter(row['label'] for row in eligible)
    assert min(labels.values())>0
    summary = dict(status='AUDITED',archive_sha256=digest,candidates={'all':len(items),'real':14863,'fake':11170},
                   eligible={'all':len(eligible),'real':labels[0],'fake':labels[1]},
                   rows=len(eligible),manifest_sha256=sha(ROOT/'data_manifest.jsonl'),dependencies=deps,
                   exact_duplicate_groups=duplicates,
                   exclusions=Counter(r['exclusion'] for r in items if 'exclusion' in r),
                   overlap_matches=Counter(r['pool'] for r in relations),audit_reference_coverage=coverage,
                   generator_metadata=False)
    dump(ROOT/'audit_lock.json',summary)
    print('AUDIT_COMPLETE',dict(labels),summary['exclusions'],flush=True)


if __name__=='__main__':
    main()
