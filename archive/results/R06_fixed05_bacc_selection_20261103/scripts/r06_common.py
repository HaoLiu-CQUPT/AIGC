import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='2'
import sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config.json').read_text())
SOURCE=Path(CFG['source']);A01=Path(CFG['external_source'])
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def dump(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def rows(p):return [json.loads(line) for line in Path(p).open(encoding='utf-8')]
def lock():
    for name,digest in json.loads((ROOT/'code_lock.json').read_text())['files'].items():assert sha(ROOT/name)==digest,name
def state(stage,**info):dump(ROOT/'status.json',dict(stage=stage,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**info))
