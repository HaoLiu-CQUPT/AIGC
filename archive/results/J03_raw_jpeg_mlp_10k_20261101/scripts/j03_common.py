import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import csv,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
R05=BASE/'R05_dda_training_scale_20261026'
J02=BASE/'J02_score_conditioned_jpeg_20261027'
J01=BASE/'J01_jpeg_quality_trajectory_20261026'
A01=BASE/'A01_aigc_official_full_test_20261020'
CFG=json.loads((ROOT/'config.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def rows(p):return [json.loads(s) for s in Path(p).open(encoding='utf-8')]
def csvread(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rs for k in r))
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def status(stage,**kw):dump(ROOT/'status.json',dict(stage=stage,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
def checklock():
 for p,h in json.loads((ROOT/'code_lock.json').read_text())['files'].items():assert sha(ROOT/p)==h,p
def pix(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
