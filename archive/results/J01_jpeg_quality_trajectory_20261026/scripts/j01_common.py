import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='2'
import sys,json,csv,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT.parent
A01=RESULTS/'A01_aigc_official_full_test_20261020'
R00=RESULTS/'R00_learned_response_mlp_20261017'
R01=RESULTS/'R01_cross_detector_old_vs_learned_20261017'
DETS={'dda':1024,'npr':512,'univfd':768,'rine4':1024}
QUALITIES=[0,95,90,80,60,40]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def readcsv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def records():return [json.loads(s) for s in (ROOT/'sample_manifest.jsonl').open()]
def check_lock():
    x=json.loads((ROOT/'protocol_lock.json').read_text())
    for p,v in x['files'].items():assert sha(ROOT/p)==v,p
def status(phase,**kw):dump(ROOT/'pipeline_status.json',dict(status='RUNNING',phase=phase,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
