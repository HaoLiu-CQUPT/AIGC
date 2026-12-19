from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
import hashlib
import importlib.util
import tarfile
import time

from run_common import CFG, R25, ROOT, dump, read, rows, sha, verified, write_rows

from PIL import Image, ImageOps

AUDIT = ROOT/'audit'
ARCHIVE = Path(CFG['aiginow_archive'])
spec = importlib.util.spec_from_file_location('audit_r25', R25/'scripts/audit.py')
audit = importlib.util.module_from_spec(spec)
verified(Path(spec.origin), read(R25/'code_lock.json')['files']['scripts/audit.py'])
spec.loader.exec_module(audit)


def fingerprint(item):
    name, raw = item
    path = PurePosixPath(name)
    root, generator, subset, label, _ = path.parts
    assert root == 'AIGI-Now' and label in audit.SPLIT
    identity = 'AIN_'+hashlib.sha256(name.encode()).hexdigest()
    target = AUDIT/'images'/path
    entry = dict(id=identity, member=name, generator=generator, subset=subset, label=audit.SPLIT[label],
                 source_path=str(target), vae_seed=int(hashlib.sha256(identity.encode()).hexdigest()[:8],16),
                 file_sha256=hashlib.sha256(raw).hexdigest())
    try:
        with Image.open(BytesIO(raw)) as image:
            rgb = ImageOps.exif_transpose(image).convert('RGB')
        aligned = audit.align(rgb)
        phash, dhash = audit.perceptual(rgb)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        entry.update(decode_ok=True, pixel_sha256=audit.pixel(rgb), aligned_pixel_sha256=audit.pixel(aligned),
                     width=rgb.width, height=rgb.height, phash=phash, dhash=dhash)
    except (ValueError,OSError,Image.DecompressionBombError) as exc:
        entry.update(decode_ok=False, failure=repr(exc))
    return entry


def extract():
    manifest = AUDIT/'raw_inventory.jsonl'
    receipt = AUDIT/'raw_inventory.json'
    if receipt.exists():
        info = read(receipt)
        assert ARCHIVE.stat().st_size == info['archive_bytes']
        return list(rows(verified(manifest, info['inventory_sha256']))), info['archive_sha256']
    started = time.monotonic()
    archive_hash = sha(ARCHIVE)
    found, names, skipped = [], set(), []
    with tarfile.open(ARCHIVE, 'r|gz') as archive, ThreadPoolExecutor(max_workers=12) as pool:
        block = []
        for obj in archive:
            if obj.isdir():
                continue
            path = PurePosixPath(obj.name)
            assert not path.is_absolute() and '..' not in path.parts and path.parts[0]=='AIGI-Now', obj.name
            if len(path.parts)!=5 or path.parts[3] not in audit.SPLIT:
                skipped.append(obj.name)
                continue
            assert obj.isfile() and obj.name not in names and path.suffix.lower() in ('.png','.jpg','.jpeg','.webp'), obj.name
            names.add(obj.name)
            block.append((obj.name, archive.extractfile(obj).read()))
            if len(block) == 128:
                found.extend(pool.map(fingerprint, block))
                block.clear()
                dump(AUDIT/'progress.json', dict(stage='EXTRACTING', complete=len(found),
                                                seconds=time.monotonic()-started))
        found.extend(pool.map(fingerprint, block))
    assert len(found)==36000, len(found)
    found.sort(key=lambda row:row['member'])
    write_rows(manifest, found)
    dump(receipt, dict(archive_sha256=archive_hash, archive_bytes=ARCHIVE.stat().st_size, rows=len(found),
                       inventory_sha256=sha(manifest), auxiliary_members=skipped))
    return found, archive_hash


def match(records):
    exact, buckets, refs, coverage, near_coverage, digests = audit.reference_index()
    r25_lock = read(R25/'sample_lock.json')
    r25_manifest = R25/'data_manifest.jsonl'
    for row in rows(verified(r25_manifest, r25_lock['manifest_sha256'])):
        key = len(refs)
        refs.append(('AIGIBench', row['archive']+'/'+row['member'], None,None,None))
        for field in audit.HASHES:
            exact[field, row[field]].append(key)
    coverage['AIGIBench'] = r25_lock['rows']
    digests[str(r25_manifest)] = r25_lock['manifest_sha256']
    source = ROOT.parent/'R05_dda_training_scale_20261026/audit_manifest.jsonl'
    known_coco = {r['base_id'] for r in rows(source) if r.get('base_id')}
    suspect_keys = set()
    progress = AUDIT/'progress.json'
    for count, row in enumerate(records, 1):
        if not row['decode_ok']:
            continue
        hits = {}
        for field in audit.HASHES:
            for key in exact.get((field,row[field]), ()):
                hits.setdefault(key, 'exact_'+field)
        ph, dh = int(row['phash'],16), int(row['dhash'],16)
        ratio = row['width']/row['height']
        candidates = set().union(*(buckets.get(slot, ()) for slot in audit.part_keys(ph)))
        for key in candidates.difference(hits):
            _, _, p, d, ref_ratio = refs[key]
            if (p is not None and d is not None and bin(ph^p).count('1')<=4 and bin(dh^d).count('1')<=4
                    and (ref_ratio is None or abs(ratio/ref_ratio-1)<=.02)):
                hits[key] = 'conservative_perceptual_candidate'
        row['overlap_flags'] = sorted({refs[key][0] for key in hits})
        stem = PurePosixPath(row['member']).stem
        if stem in known_coco:
            row['overlap_flags'].append('DDA_R05_COCO_content_id')
            yield dict(id=row['id'], kind='DDA_R05_COCO_content_id', reason='matching COCO content ID', reference_path=stem)
        if any(flag.startswith('DDA_') for flag in row['overlap_flags']) and len(stem)==12 and stem.isdecimal():
            suspect_keys.add(stem)
        for key, reason in sorted(hits.items()):
            yield dict(id=row['id'], kind=refs[key][0], reason=reason, reference_path=refs[key][1])
        if count % 1000 == 0:
            dump(progress, dict(stage='CONTENT_OVERLAP', complete=count, total=len(records)))
    for row in records:
        if (row['decode_ok'] and PurePosixPath(row['member']).stem in suspect_keys
                and not any(flag.startswith('DDA_') for flag in row['overlap_flags'])):
            row['overlap_flags'].append('DDA_shared_content_id')
            yield dict(id=row['id'], kind='DDA_shared_content_id', reason='linked content ID', reference_path=None)
    dump(AUDIT/'reference_coverage.json', dict(exact=coverage, perceptual=near_coverage, files=digests))


def main():
    AUDIT.mkdir(exist_ok=True)
    marker = AUDIT/'sample_lock.json'
    if marker.exists():
        verified(AUDIT/'aiginow_manifest.jsonl', read(marker)['manifest_sha256'])
        return
    records, archive_hash = extract()
    dump(AUDIT/'progress.json', dict(stage='INDEXING_REFERENCES', total=len(records)))
    write_rows(AUDIT/'overlap_relations.jsonl', match(records))
    eligible, excluded = [], []
    for row in records:
        if row['decode_ok'] and not any(flag.startswith('DDA_') for flag in row['overlap_flags']):
            row['index'] = len(eligible)
            eligible.append(row)
        else:
            excluded.append(row)
    manifest = AUDIT/'aiginow_manifest.jsonl'
    write_rows(manifest, eligible)
    write_rows(AUDIT/'exclusions.jsonl', excluded)
    groups = Counter((r['generator'],r['subset'],r['label']) for r in eligible)
    assert len({g for g,_,_ in groups}) == 9
    for g,s,_ in groups:
        assert groups[g,s,0] and groups[g,s,1], (g,s)
    dump(marker, dict(status='COMPLETE', rows=len(eligible), official_rows=len(records), exclusions=len(excluded),
         unreadable=sum(not r['decode_ok'] for r in excluded), archive_sha256=archive_hash, manifest_sha256=sha(manifest),
         exact_internal_pixel_duplicates=len(eligible)-len({r['pixel_sha256'] for r in eligible}),
         overlap_counts=dict(Counter(flag for row in records for flag in row.get('overlap_flags',[]))),
         groups=[dict(generator=g,subset=s,label=y,rows=n) for (g,s,y),n in sorted(groups.items())],
         exclusions_sha256=sha(AUDIT/'exclusions.jsonl'), relations_sha256=sha(AUDIT/'overlap_relations.jsonl')))
    dump(AUDIT/'progress.json',dict(stage='COMPLETE', complete=len(eligible), total=len(records)))


if __name__=='__main__':
    import fcntl
    lockfile=ROOT/'inventory.lock'
    with lockfile.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
