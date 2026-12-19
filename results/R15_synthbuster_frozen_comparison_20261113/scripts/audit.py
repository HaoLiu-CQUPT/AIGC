"""Verify paired dataset archives and screen content against existing manifests."""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from r07_common import A01, CFG, ROOT, SOURCE, dump, lock, rows, sha

R10 = ROOT.with_name('R10_GenImage_frozen_comparison_20261105')
SYNTH = Path(CFG['synthbuster'])
GENERATORS = (
    'dalle2', 'dalle3', 'firefly', 'glide', 'midjourney-v5',
    'stable-diffusion-1-3', 'stable-diffusion-1-4', 'stable-diffusion-2',
    'stable-diffusion-xl',
)
HASHES = ('file_sha256', 'pixel_sha256', 'aligned_pixel_sha256')
PARTS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write_rows(path, items):
    temp = path.with_suffix('.incoming')
    with temp.open('w', encoding='utf8') as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    temp.replace(path)


def file_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def pixel(im):
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def bits(array):
    return np.packbits(array.ravel()).tobytes().hex()


def perceptual(im):
    coeff = dctn(np.asarray(im.resize((32, 32), Image.Resampling.LANCZOS).convert('L'), float),
                 type=2, norm='ortho')[:8, :8]
    small = np.asarray(im.resize((9, 8), Image.Resampling.LANCZOS).convert('L'))
    return bits(coeff > np.median(coeff.ravel()[1:])), bits(small[:, 1:] > small[:, :-1])


def inspect(job):
    archive_member, base, group, label = job
    path = base / archive_member.filename
    sid = 'S_' + hashlib.sha256(archive_member.filename.encode()).hexdigest()
    record = dict(id=sid, generator=group, label=label, prompt_id=path.stem,
                  source_path=str(path), vae_seed=int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16))
    try:
        import zlib
        data = path.read_bytes()
        if len(data) != archive_member.file_size or zlib.crc32(data) != archive_member.CRC:
            raise OSError('extracted member does not match archive CRC and size')
        from io import BytesIO
        with Image.open(BytesIO(data)) as im:
            file_format = im.format
            rgb = ImageOps.exif_transpose(im).convert('RGB')
        w, h = rgb.size
        aw, ah = w // 8 * 8, h // 8 * 8
        if min(aw, ah) == 0:
            raise ValueError('image too small for alignment')
        left, top = (w-aw)//2, (h-ah)//2
        aligned = rgb.crop((left, top, left+aw, top+ah))
        phash, dhash = perceptual(rgb)
        record.update(file_sha256=hashlib.sha256(data).hexdigest(), pixel_sha256=pixel(rgb),
                      aligned_pixel_sha256=pixel(aligned), phash=phash, dhash=dhash,
                      width=w, height=h, aligned_width=aw, aligned_height=ah,
                      crop_left=left, crop_top=top, format=file_format, decode_ok=True)
    except (OSError, ValueError) as error:
        record.update(decode_ok=False, failure=repr(error))
    return record


def fake_jobs():
    archive = SYNTH / 'downloads/synthbuster.zip'
    expected = '0695bd328e16ea21c5c9cc2ae1d994ff'
    assert file_digest(archive, 'md5') == expected
    with zipfile.ZipFile(archive) as zf:
        images = sorted((m for m in zf.infolist() if m.filename.endswith('.png')),
                        key=lambda item: item.filename)
    jobs = [(m, SYNTH/'extracted', m.filename.split('/')[1], 1) for m in images]
    assert Counter(j[2] for j in jobs) == dict.fromkeys(GENERATORS, 1000)
    return jobs


def real_jobs():
    archive = SYNTH / 'downloads/real_RAISE_1k.zip'
    assert file_digest(archive, 'md5') == 'a6aad7728226218f22a28b9c9aacaa2c'
    base = SYNTH / 'extracted'
    with zipfile.ZipFile(archive) as zf:
        images = sorted((m for m in zf.infolist() if m.filename.endswith('.png')),
                        key=lambda item: item.filename)
        assert len(images) == 1000 and all(m.filename == 'real_RAISE_1k/' + m.filename.split('/')[-1]
                                          for m in images)
        for member in images:
            path = base/member.filename
            if not path.exists():
                zf.extract(member, base)
    return [(m, base, 'RAISE-1k', 0) for m in images]


def inspect_all(jobs, name):
    result = []
    with ThreadPoolExecutor(8) as pool:
        for off in range(0, len(jobs), 256):
            result.extend(pool.map(inspect, jobs[off:off+256]))
            if off % 1024 == 0:
                dump(ROOT/'audit_progress.json', dict(stage=name, done=len(result), total=len(jobs)))
    return result


def scan(images):
    inputs = {
        SOURCE/'audit_manifest.jsonl': 'DDA_development',
        A01/'seen_content.jsonl': 'legacy',
        R10/'legacy_reference_audit_cache.jsonl': 'legacy_cache',
        A01/'data_manifest.jsonl': 'A01',
        R10/'data_manifest.jsonl': 'GenImage',
        ROOT.with_name('J02_score_conditioned_jpeg_20261027')/'genimage_manifest.jsonl': 'J02_J03',
    }
    keys = defaultdict(list)
    buckets = defaultdict(list)
    refs = []
    for path, kind in inputs.items():
        for row in rows(path):
            group = kind
            if kind == 'legacy_cache':
                row = row['record']
            if kind in ('legacy', 'legacy_cache'):
                members = row.get('members', [])
                if any(m.get('status') == 'development_seen' for m in members):
                    group = 'DDA_old_development'
                elif any(m.get('pool') == 'AIGC_fixed_sample_including_ProGAN' for m in members):
                    group = 'A01'
                else:
                    group = 'legacy_retrospective'
            if row.get('error') or not row.get('decode_ok', True):
                continue
            j = len(refs)
            refs.append((group, row))
            for field in HASHES:
                if row.get(field):
                    keys[field, row[field]].append(j)
            if row.get('phash') and row.get('dhash'):
                ph = int(row['phash'], 16)
                for n, (off, width) in enumerate(PARTS):
                    buckets[n, (ph >> off) & ((1 << width)-1)].append(j)

    relations = []
    for row in images:
        if not row['decode_ok']:
            continue
        hits = {}
        for field in HASHES:
            for j in keys.get((field, row[field]), ()):
                hits.setdefault(j, 'exact_' + field)
        ph, dh = int(row['phash'], 16), int(row['dhash'], 16)
        candidates = set()
        for n, (off, width) in enumerate(PARTS):
            candidates.update(buckets.get((n, (ph >> off) & ((1 << width)-1)), ()))
        for j in candidates.difference(hits):
            _, ref = refs[j]
            if bin(ph ^ int(ref['phash'], 16)).count('1') > 4 or bin(dh ^ int(ref['dhash'], 16)).count('1') > 4:
                continue
            if ref.get('width') and abs((row['width']/row['height'])/(ref['width']/ref['height'])-1) > .02:
                continue
            hits[j] = 'conservative_perceptual_candidate'
        row['overlap_flags'] = sorted({refs[j][0] for j in hits})
        for j, match in sorted(hits.items()):
            kind, ref = refs[j]
            relations.append(dict(id=row['id'], prompt_id=row['prompt_id'], kind=kind, match=match,
                                  reference_path=ref.get('source_path')))
    return relations, {str(path): sha(path) for path in inputs}, dict(Counter(k for k, _ in refs))


def main():
    import sys
    lock()
    if sys.argv[1:] == ['--fake']:
        if not (ROOT/'fake_audit.jsonl').exists():
            write_rows(ROOT/'fake_audit.jsonl', inspect_all(fake_jobs(), 'fake'))
        return
    fake = rows(ROOT/'fake_audit.jsonl')
    real = inspect_all(real_jobs(), 'real')
    assert len(fake) == 9000 and len(real) == 1000
    with (SYNTH/'extracted/synthbuster/prompts.csv').open(encoding='utf8', newline='') as stream:
        prompts = {r[0] for r in list(csv.reader(stream))[1:] if r}
    assert len(prompts) == 1000
    for items in [real, *([r for r in fake if r['generator']==g] for g in GENERATORS)]:
        assert len(items) == 1000 and {r['prompt_id'] for r in items} == prompts
    data = real + fake
    relations, dependencies, coverage = scan(data)
    write_rows(ROOT/'overlap_relations.jsonl', relations)
    bad = {r['prompt_id'] for r in data if not r['decode_ok'] or
           any(k.startswith('DDA') for k in r.get('overlap_flags', []))}
    external = {r['prompt_id'] for r in data if r.get('overlap_flags')}
    eligible = [r for r in data if r['prompt_id'] not in bad]
    write_rows(ROOT/'data_manifest.jsonl', eligible)
    write_rows(ROOT/'input_exclusions.jsonl', (r for r in data if r['prompt_id'] in bad))
    (ROOT/'scope_masks').mkdir(exist_ok=True)
    masks = {}
    for scope in CFG['evaluation_scopes']:
        values = np.array([scope != 'external_overlap_excluded' or r['prompt_id'] not in external
                           for r in eligible], bool)
        path = ROOT/'scope_masks'/f'{scope}.npy'
        np.save(path, values)
        masks[scope] = dict(rows=int(values.sum()), sha256=sha(path))
    dump(ROOT/'sample_lock.json', dict(manifest_sha256=sha(ROOT/'data_manifest.jsonl'),
                                      rows=len(eligible), scope_masks=masks, dependencies=dependencies))
    dump(ROOT/'audit_summary.json', dict(candidate_rows=len(data), candidate_real=1000, candidate_fake=9000,
                                        eligible_rows=len(eligible), excluded_prompt_groups=len(bad),
                                        external_flagged_prompt_groups=len(external), matches=len(relations),
                                        match_counts=dict(Counter(r['kind'] for r in relations)),
                                        reference_counts=coverage, scopes=masks,
                                        inventory=[dict(generator=g, format=f, width=w, height=h, count=n)
                                                   for (g,f,w,h),n in Counter(
                                                       (r['generator'],r['format'],r['width'],r['height'])
                                                       for r in data if r['decode_ok']).items()]))
    print('AUDIT_COMPLETE', len(eligible), len(relations), flush=True)


if __name__ == '__main__':
    main()
