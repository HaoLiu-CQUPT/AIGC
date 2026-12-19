import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
R29 = ROOT.with_name('R29_jpeg_probability_crossing_20261202')
R21 = ROOT.with_name('R21_adaptive_jpeg8_20261124')
R25 = ROOT.with_name('R25_AIGIBench_R21_frozen_20261129')
R10 = ROOT.with_name('R10_GenImage_frozen_comparison_20261105')
DETECTORS = ('univfd', 'rine4', 'dda', 'fatformer', 'c2pclip')
SEEDS = (20261014, 20261015, 20261016)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


CFG = read(ROOT/'config.json')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verified(path, digest):
    assert sha(path) == digest, path
    return path


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def rows(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def write_rows(path, values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in values:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def lock():
    for name, digest in read(ROOT/'code_lock.json')['files'].items():
        verified(ROOT/name, digest)
