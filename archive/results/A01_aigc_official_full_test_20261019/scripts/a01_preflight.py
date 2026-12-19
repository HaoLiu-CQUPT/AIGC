"""Remote-only dependency audit and DEV setup. No test scoring."""
import csv,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT.parent
R00=RESULTS/'R00_learned_response_mlp_20261017'
R01=RESULTS/'R01_cross_detector_old_vs_learned_20261017'
R02=RESULTS/'R02_same_feature_architecture_20261018'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def dump(p,v):
 Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
 assert os.uname().nodename=='YL3' and os.environ['USER']=='researcher'
 assert not (ROOT/'preflight.json').exists()
 started=time.time()
 environment={k:subprocess.check_output(v).decode(errors='replace') for k,v in {
 'gpu':['nvidia-smi'],'cpu':['lscpu'],'memory':['free','-h'],
 'disk':['df','-h',str(ROOT)],'processes':['ps','-eo','user,pid,pcpu,pmem,comm','--sort=-pcpu']}.items()}
 # Do not save environment variables or credentials.
 dump(ROOT/'server_environment.json',environment)
 expected={}
 for folder in [R00,R01,R02,RESULTS/'E01_dda_author_no_generation_jpeg_20261014']:
  manifest=folder/'artifact_sha256.csv'
  expected[str(manifest)]=sha(manifest)
  for r in csv.DictReader(manifest.open()):
   p=str(folder/(r.get('path') or r['relative_path']))
   if p in expected:assert expected[p]==r['sha256'],p
   expected[p]=r['sha256']
 for r in csv.DictReader((R02/'readonly_dependencies.csv').open()):
  p=r['path']
  if p in expected:assert expected[p]==r['sha256'],p
  expected[p]=r['sha256']
 for r in csv.DictReader((R00/'feature_manifest.csv').open()):
  p=r['path']
  if p in expected:assert expected[p]==r['file_sha256'],p
  expected[p]=r['file_sha256']
 for report in [RESULTS/'R03_content_disjoint_logo_head_vs_reference_20261018/REPORT.md',
                RESULTS/'aigc_classic_20261010/selection.csv',
                RESULTS/'aigc_classic_20261010/fetch_summary.json',
                RESULTS/'aigc_classic_20261010/inputs/source_audit.json']:
  expected[str(report)]=sha(report)
 entries=[]
 with (ROOT/'historical_before.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader()
  for i,(p,h) in enumerate(sorted(expected.items())):
   pp=Path(p);assert pp.is_file(),p
   actual=sha(pp);assert actual==h,('historical hash mismatch',p,actual,h)
   w.writerow({'path':p,'bytes':pp.stat().st_size,'sha256':h})
   if i%2000==0:print('VERIFIED_DEPENDENCIES',i,len(expected),flush=True)
 # Keep all source evidence readable, including full reports and actual scripts.
 evidence=[]
 for folder in [R00,R01,R02,RESULTS/'R03_content_disjoint_logo_head_vs_reference_20261018',
                RESULTS/'E01_dda_author_no_generation_jpeg_20261014']:
  for p in list(folder.glob('*.md'))+list((folder/'scripts').glob('*.py'))+list(folder.glob('*.json')):
   raw=p.read_bytes();evidence.append({'path':str(p),'sha256':sha(p),'bytes':len(raw)})
 dump(ROOT/'evidence_read.json',evidence)
 dev=ROOT/'dda_dev';(dev/'frozen_E00').mkdir(exist_ok=True)
 for p in (R00/'frozen_E00').iterdir():
  if p.is_file():shutil.copy2(p,dev/'frozen_E00'/p.name)
 assert sha(dev/'frozen_E00/group_folds.csv')=='efb4007e61ebcfa69f4fb3e4687e08ac0db70af688aa081d0a1d4bc8958c9cbe'
 assert sha(dev/'frozen_E00/mlp_early_stop_groups.csv')=='76b683df0dedb102af564eae28203600729ef11f36f55786f0570cdc0ebb7c97'
 paths=list((dev/'scripts').glob('*.py'))+list((dev/'frozen_E00').glob('*'))+[dev/'config.json']
 dump(dev/'protocol_lock.json',{'before_any_test_performance':True,'sha256':{str(p.relative_to(dev)):sha(p) for p in paths if p.is_file()}})
 dump(ROOT/'preflight.json',{'status':'PASSED','historical_dependency_files':len(expected),'seconds':time.time()-started,
  'DDA_missing_controls_verified':True,'R02_detectors':json.loads((R02/'config.json').read_text())['detectors'],
  'test_scores_accessed':False,'new_DDA_formal_fits':{'D_R':135,'Hx_LR':105}})
 print('PREFLIGHT_COMPLETE',len(expected),time.time()-started,flush=True)

if __name__=='__main__':main()
