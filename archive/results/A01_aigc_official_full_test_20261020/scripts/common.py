import os, sys
sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import hashlib, json, csv, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT.parent
PRIOR = RESULTS / 'A01_aigc_official_full_test_20261019'
DOWNLOAD = PRIOR / 'continuation_network_restored'
ARCHIVE = DOWNLOAD / 'data/test_set.zip'
R00 = RESULTS / 'R00_learned_response_mlp_20261017'
R01 = RESULTS / 'R01_cross_detector_old_vs_learned_20261017'
R02 = RESULTS / 'R02_same_feature_architecture_20261018'
VAE = RESULTS / 'dual_reference_20260922/vae_sd21'
REPOS = RESULTS / 'cross_baseline_20260929/repos'
DETECTORS = {'dda':1024, 'npr':512, 'univfd':768, 'rine4':1024}
SLOTS = {'S_X':[0,0,0], 'S_J':[0,1,0], 'S_V':[0,0,2], 'S_R':[0,1,2], 'D_R':[0,1,2]}
SHARD = 1024

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(8*1024*1024), b''): h.update(data)
    return h.hexdigest()

def dump(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def csvread(path):
    with Path(path).open(encoding='utf-8', newline='') as handle: return list(csv.DictReader(handle))

def csvwrite(path, rows, fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as handle:
        names=fields if fields is not None else list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(handle,fieldnames=names);w.writeheader();w.writerows(rows)

def records():
    return [json.loads(line) for line in (ROOT/'data_manifest.jsonl').open()]

def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
