"""Inventory the pinned official ZIPs and lock the DDA-disjoint evaluation scope."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/srv/aigc/AIGIBench')
REVISION = 'e44ec40efe5117a5ccdaa6ff0e89ed934d03d310'
SPLIT = {'0_real': 0, '1_fake': 1}
HASHES = ('file_sha256', 'pixel_sha256', 'aligned_pixel_sha256')
PARTS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def metadata(path):
    return json.loads(path.read_text(encoding='utf8'))


def atomic(path, text):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text, encoding='utf8')
    temporary.replace(path)


def dump(path, value):
    atomic(path, json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def rows(path):
    with path.open(encoding='utf8') as stream:
        yield from map(json.loads, stream)


def write_rows(path, records):
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w', encoding='utf8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    temporary.replace(path)


def pixel(image):
    return hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()


def perceptual(image):
    # Match the reference audit's order of resize and conversion.
    coeff = dctn(np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS).convert('L'), float),
                 type=2, norm='ortho')[:8, :8]
    small = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS).convert('L'))
    return [np.packbits(bits.ravel()).tobytes().hex()
            for bits in (coeff > np.median(coeff.ravel()[1:]), small[:, 1:] > small[:, :-1])]


def image_pair(raw):
    with Image.open(BytesIO(raw)) as image:
        upright = ImageOps.exif_transpose(image).convert('RGB')
        return image.convert('RGB'), upright


def align(rgb):
    w, h = rgb.size
    aw, ah = w//8*8, h//8*8
    if not min(aw, ah):
        raise ValueError('Image too small for alignment')
    left, top = (w-aw)//2, (h-ah)//2
    return rgb.crop((left, top, left+aw, top+ah))


def inspect_archive(item):
    path = DATA/item['path']
    out = ROOT/'audit_shards'/f'{path.stem}.jsonl'
    receipt = out.with_suffix('.json')
    if receipt.is_file():
        prior = metadata(receipt)
        assert prior['archive_sha256'] == item['sha256'] and sha(out) == prior['sha256']
        return prior
    assert path.stat().st_size == item['size'] and sha(path) == item['sha256'], path
    parts = []
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        assert len({entry.filename for entry in entries}) == len(entries), path
        for entry in entries:
            member = PurePosixPath(entry.filename)
            labels = [SPLIT[part] for part in member.parts[:-1] if part in SPLIT]
            assert len(labels) == 1 and member.suffix.lower() in {'.jpg', '.jpeg', '.png'}, entry.filename
            identifier = 'AIGI_'+hashlib.sha256(f'{path.name}/{entry.filename}'.encode()).hexdigest()
            row = dict(id=identifier, generator=path.stem, label=labels[0], archive=path.name,
                       member=entry.filename, vae_seed=int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16))
            try:
                raw = archive.read(entry)
                with Image.open(BytesIO(raw)) as image:
                    image_format = image.format
                    rgb = ImageOps.exif_transpose(image).convert('RGB')
                aligned = align(rgb)
                phash, dhash = perceptual(rgb)
                full_pixel = pixel(rgb)
                row.update(decode_ok=True, file_sha256=hashlib.sha256(raw).hexdigest(),
                           pixel_sha256=full_pixel, aligned_pixel_sha256=full_pixel if rgb.size==aligned.size else pixel(aligned),
                           phash=phash, dhash=dhash, width=rgb.width, height=rgb.height, format=image_format)
            except (OSError, ValueError, zipfile.BadZipFile, Image.DecompressionBombError) as error:
                row.update(decode_ok=False, failure=repr(error))
            parts.append(row)
    write_rows(out, parts)
    result = dict(archive=path.name, archive_sha256=item['sha256'], sha256=sha(out), rows=len(parts),
                  decoded=sum(r['decode_ok'] for r in parts), labels=dict(Counter(r['label'] for r in parts)))
    dump(receipt, result)
    print('AUDITED_ARCHIVE', result, flush=True)
    return result


def legacy_kind(row):
    members = row.get('members', [])
    if any(item.get('status') == 'development_seen' for item in members):
        return 'DDA_legacy_development'
    if any(item.get('pool') == 'AIGC_fixed_sample_including_ProGAN' for item in members):
        return 'A01'
    return 'legacy_external'


def part_keys(ph):
    return [(n, (ph >> off) & ((1 << width)-1)) for n, (off, width) in enumerate(PARTS)]


def reference_index():
    base = ROOT.parent
    a01 = base/'A01_aigc_official_full_test_20261020'
    gen = base/'R10_GenImage_frozen_comparison_20261105'
    inputs = {
        base/'R05_dda_training_scale_20261026/audit_manifest.jsonl': 'DDA_R05_pool',
        a01/'data_manifest.jsonl': 'A01',
        a01/'seen_content.jsonl': 'legacy',
        gen/'legacy_reference_audit_cache.jsonl': 'legacy_cache',
        gen/'data_manifest.jsonl': 'GenImage',
        base/'J02_score_conditioned_jpeg_20261027/genimage_manifest.jsonl': 'J02_J03',
        base/'R15_synthbuster_frozen_comparison_20261113/data_manifest.jsonl': 'Synthbuster',
        base/'R19_R17_Chameleon_20261120/data_manifest.jsonl': 'Chameleon',
    }
    exact, buckets, references = defaultdict(list), defaultdict(list), []
    coverage, near_coverage = Counter(), Counter()
    for path, kind in inputs.items():
        for row in rows(path):
            if kind == 'legacy_cache':
                row = row['record']
            group = legacy_kind(row) if kind in ('legacy', 'legacy_cache') else kind
            if row.get('error') or not row.get('decode_ok', bool(row.get('pixel_sha256'))):
                continue
            key = len(references)
            ph = int(row['phash'], 16) if row.get('phash') else None
            dh = int(row['dhash'], 16) if row.get('dhash') else None
            ratio = row['width']/row['height'] if row.get('width') and row.get('height') else None
            references.append((group, row.get('source_path'), ph, dh, ratio))
            coverage[group] += 1
            for field in HASHES:
                if row.get(field):
                    exact[field, row[field]].append(key)
            if ph is not None and dh is not None:
                near_coverage[group] += 1
                for slot in part_keys(ph):
                    buckets[slot].append(key)
    assert coverage['DDA_R05_pool'] and near_coverage['DDA_R05_pool'] and coverage['DDA_legacy_development']
    return exact, buckets, references, dict(coverage), dict(near_coverage), {str(path):sha(path) for path in inputs}


def scan(records):
    exact, buckets, refs, coverage, near_coverage, deps = reference_index()
    for count, row in enumerate(records, 1):
        if not row['decode_ok']:
            continue
        hits = {}
        for field in HASHES:
            for key in exact.get((field, row[field]), ()):
                hits.setdefault(key, 'exact_'+field)
        ph, dh = int(row['phash'], 16), int(row['dhash'], 16)
        ratio = row['width']/row['height']
        candidates = set().union(*(buckets.get(slot, ()) for slot in part_keys(ph)))
        for key in candidates.difference(hits):
            _, _, ref_ph, ref_dh, ref_ratio = refs[key]
            if bin(ph ^ ref_ph).count('1') <= 4 and bin(dh ^ ref_dh).count('1') <= 4:
                if ref_ratio is None or abs(ratio/ref_ratio-1) <= .02:
                    hits[key] = 'conservative_perceptual_candidate'
        row['overlap_flags'] = sorted({refs[key][0] for key in hits})
        for key, reason in sorted(hits.items()):
            yield dict(id=row['id'], kind=refs[key][0], reason=reason, reference_path=refs[key][1])
        if count % 2000 == 0:
            dump(ROOT/'audit_progress.json', dict(stage='CONTENT_OVERLAP', done=count, total=len(records)))
    dump(ROOT/'audit_reference_coverage.json', dict(exact=coverage, perceptual=near_coverage, dependencies=deps))


def main():
    if (ROOT/'sample_lock.json').exists():
        assert metadata(ROOT/'sample_lock.json')['manifest_sha256'] == sha(ROOT/'data_manifest.jsonl')
        return
    parts = ROOT/'audit_shards'
    parts.mkdir(exist_ok=True)
    manifest = metadata(DATA/'manifest.json')
    assert manifest['repo'] == 'HorizonTEL/AIGIBench' and manifest['revision'] == REVISION
    assert len(manifest['files']) == 25
    dump(ROOT/'audit_progress.json', dict(stage='ARCHIVE_CHECK_AND_DECODE', total_archives=25))
    with ThreadPoolExecutor(max_workers=6) as pool:
        inventory = list(pool.map(inspect_archive, manifest['files']))
    all_rows = [row for package in manifest['files'] for row in rows(parts/(Path(package['path']).stem+'.jsonl'))]
    write_rows(ROOT/'overlap_relations.jsonl', scan(all_rows))
    eligible, excluded = [], []
    for row in all_rows:
        if row['decode_ok'] and not any(flag.startswith('DDA_') for flag in row['overlap_flags']):
            row['index'] = len(eligible)
            eligible.append(row)
        else:
            excluded.append(row)
    assert len({(row['generator'], row['label']) for row in eligible}) == 50
    write_rows(ROOT/'data_manifest.jsonl', eligible)
    write_rows(ROOT/'input_exclusions.jsonl', excluded)
    dump(ROOT/'audit_summary.json', dict(status='COMPLETE', revision=REVISION, inventory=inventory,
         official_rows=len(all_rows), eligible_rows=len(eligible), excluded_rows=len(excluded),
         unreadable=sum(not r['decode_ok'] for r in excluded),
         overlap_flags=dict(Counter(flag for row in all_rows for flag in row.get('overlap_flags', []))),
         within_test_exact_rgb_duplicate_rows=len(eligible)-len({r['pixel_sha256'] for r in eligible}),
         inventory_after_exclusions=[dict(generator=g, label=y, rows=n) for (g,y), n in
                                     sorted(Counter((r['generator'],r['label']) for r in eligible).items())]))
    dump(ROOT/'sample_lock.json', dict(revision=REVISION, rows=len(eligible),
         manifest_sha256=sha(ROOT/'data_manifest.jsonl'), official_manifest_sha256=sha(DATA/'manifest.json'),
         exclusions_sha256=sha(ROOT/'input_exclusions.jsonl'), relations_sha256=sha(ROOT/'overlap_relations.jsonl'),
         audit_code_sha256=sha(__file__)))
    print('AUDIT_COMPLETE', len(all_rows), len(eligible), len(excluded), flush=True)


if __name__ == '__main__':
    main()
