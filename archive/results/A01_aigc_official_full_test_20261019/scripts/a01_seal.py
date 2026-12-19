"""Seal closed artifacts from the explicitly incomplete A01 attempt."""
import csv,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert json.loads((ROOT/'completion.json').read_text())['status']=='BLOCKED_DATA_DOWNLOAD'
 # Supplemental detector/VAE dependency audit happened after DEV; keep timing explicit.
 dep=list(csv.DictReader((ROOT/'base_detector_dependency_audit.csv').open()))
 for r in dep:assert sha(Path(r['path']))==r['sha256'],r['path']
 (ROOT/'base_detector_dependency_after.json').write_text(json.dumps({'status':'PASSED','files':len(dep),'source_manifest_sha256':sha(ROOT/'base_detector_dependency_audit.csv'),'scope':'supplementary audit/postcheck before TEST; not an initial-run snapshot'},indent=2))
 p=ROOT/'REPORT.md';text=p.read_text(encoding='utf-8')
 addition=f'\n补充依赖核验：在DEV重载后、任何TEST前，另外读取了{len(dep)}份原始DDA/NPR/UnivFD/RINE及CLIP/DINO/VAE权重与实际源码，全部与历史冻结摘要一致，并在封存时再次核验。见base_detector_dependency_audit.csv及base_detector_dependency_after.json；此补查明确发生于DEV之后，不冒称初始时刻快照。\n'
 if '补充依赖核验：' not in text:p.write_text(text+addition,encoding='utf-8')
 paths=[ROOT/'protocol.md',ROOT/'config.json']+list((ROOT/'scripts').glob('*.py'))
 (ROOT/'code_lock.json').write_text(json.dumps({'before_any_test_performance':True,'test_performance_never_accessed':True,'files':{str(p.relative_to(ROOT)):sha(p) for p in paths}},indent=2))
 excluded={'artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json','delivery_archive.json'}
 rows=[]
 for p in sorted(ROOT.rglob('*')):
  if p.is_file() and p.name not in excluded and '__pycache__' not in p.parts:
   rows.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
 with (ROOT/'artifact_sha256.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(rows)
 meta={'status':'SEALED_PARTIAL_BLOCKED_DELIVERY','requested_full_test_complete':False,'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'manifest_sha256':sha(ROOT/'artifact_sha256.csv')}
 (ROOT/'artifact_manifest.json').write_text(json.dumps(meta,indent=2))
 archive=ROOT.parent/(ROOT.name+'_blocked_delivery.tar.gz')
 subprocess.run(['tar','--exclude=__pycache__','--exclude=SYNC_VERIFICATION.json','--exclude=delivery_archive.json','-czf',str(archive),'-C',str(ROOT),'.'],check=True)
 delivery={'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'manifest_sha256':meta['manifest_sha256']}
 (ROOT/'delivery_archive.json').write_text(json.dumps(delivery,indent=2));print(json.dumps(delivery),flush=True)
if __name__=='__main__':main()
