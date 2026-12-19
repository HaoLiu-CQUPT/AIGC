"""Supplemental raw detector/VAE/source verification against archived digests."""
import csv,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
r00=root.parent/'R00_learned_response_mlp_20261017'
r01=root.parent/'R01_cross_detector_old_vs_learned_20261017'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 expected={}
 for source in [r00/'model_source_sha256.csv',r01/'model_source_sha256.csv',r01/'verified_weight_hashes.csv']:
  for row in csv.DictReader(source.open()):expected[row['path']]=row['sha256']
 for row in json.loads((r01/'reconstruction_weight_provenance.json').read_text())['files']:expected[row['path']]=row['sha256']
 expected['/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth']='b27a31d39374803ddeff02bfabb2be76e190b04300490cddfafb24f683f37e3e'
 contract=json.loads((r00/'feature_contract.json').read_text());expected[contract['backbone_initial_file']]=contract['backbone_initial_sha256']
 rows=[]
 for p,h in expected.items():
  actual=sha(p);assert h==actual,p
  rows.append({'path':p,'bytes':Path(p).stat().st_size,'sha256':actual,'expected_historical_sha256':h,'matches':True})
 with (root/'base_detector_dependency_audit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (root/'base_detector_dependency_audit.json').write_text(json.dumps({'status':'PASSED','files':len(rows),'stage':'supplementary dependency-byte audit after DEV replay and before any TEST; compare immutable historical digests','test_forwards':0},indent=2))
 print('BASE_MODEL_VAE_SOURCE_HASHES_VERIFIED',len(rows),flush=True)
if __name__=='__main__':main()
