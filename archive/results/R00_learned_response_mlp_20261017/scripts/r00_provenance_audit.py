"""Read-only cross-check against E01 recorded implementation hashes; no model execution."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
E01=ROOT.parent/'E01_dda_author_no_generation_jpeg_20261014'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    records=list(csv.DictReader((E01/'verified_input_artifacts.csv').open(encoding='utf-8')))
    selected=[r for r in records if r['role'] in ['DDA/backbone_source','DINO_pretrained_initialization']]
    assert len(selected)>100
    checks=[]
    for r in selected:
        actual=sha(r['path']);assert actual==r['sha256'],r['path'];checks.append({'path':r['path'],'E01_sha256':r['sha256'],'actual_sha256':actual,'role':r['role']})
    (ROOT/'E01_model_source_consistency_validation.json').write_text(json.dumps({'status':'PASSED','checked_files':len(checks),'reference_manifest_sha256':sha(E01/'verified_input_artifacts.csv'),'checks':checks,'scope':'post-extraction independent source audit; no new inference/training or configuration change'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('E01_MODEL_SOURCE_CONSISTENCY_PASSED',len(checks))
if __name__=='__main__':main()
