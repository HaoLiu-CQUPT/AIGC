import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,csv,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT.parent
J01=RESULTS/'J01_jpeg_quality_trajectory_20261026'
A01=RESULTS/'A01_aigc_official_full_test_20261020'
R05=RESULTS/'R05_dda_training_scale_20261026'
CONFIG=json.loads((ROOT/'config.json').read_text())
DETS=CONFIG['detectors'];QS=CONFIG['qualities']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)

def rows(p):
    return [json.loads(s) for s in Path(p).open(encoding='utf-8')]

def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def writecsv(p,rr,fields=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    names=fields or list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rr)

def writejsonl(p,rr):
    Path(p).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr),encoding='utf-8')

def checklock():
    for p,h in json.loads((ROOT/'code_lock.json').read_text())['files'].items():assert sha(ROOT/p)==h,p

def status(stage,**kw):
    dump(ROOT/'status.json',dict(stage=stage,updated_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))

def pixelhash(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
