import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import sys,json,time,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/'config.json').read_text())
A01=Path(CONFIG['external_source'])
SHARD=CONFIG['shard_size']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def rows(p):return [json.loads(x) for x in Path(p).open(encoding='utf-8')]
def write_rows(p,rs):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8');q.replace(p)
def check_lock():
    for p,h in json.loads((ROOT/'code_lock.json').read_text())['sha256'].items():assert sha(ROOT/p)==h,p
def pixel_hash(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def state(stage,**kw):dump(ROOT/'status.json',dict(stage=stage,updated_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
