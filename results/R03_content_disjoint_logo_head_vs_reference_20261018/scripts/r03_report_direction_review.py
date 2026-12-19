"""Post-computation editorial correction only; never changes numeric artifacts or fits."""
import json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert json.loads((ROOT/'completion.json').read_text())['status']=='COMPLETE'
    p=ROOT/'REPORT.md';original=p.read_text(encoding='utf-8');lines=original.splitlines();count=0
    for i,line in enumerate(lines):
        if line.startswith('真实图误报：'):
            fixed=line.replace('点估计增加；改善，区间完全高于0','点估计增加；区间支持误报增加').replace('点估计减少；退化，区间完全低于0','点估计减少；区间支持误报减少')
            count+=int(fixed!=line);lines[i]=fixed
    if not count:print('DIRECTION_REVIEW_PASSED_NO_EDITS');return
    before=sha(p);backup=ROOT/'REPORT.before_FPR_wording_review.md';assert not backup.exists();backup.write_bytes(p.read_bytes())
    amendments=json.loads((ROOT/'implementation_amendments.json').read_text())
    record={'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':'post-computation report editorial review, before delivery','reason':'Generic AUC-direction helper also labeled positive FPR differences as improvement and negative FPR differences as degeneration; correct only the FPR prose direction. Numeric values, CIs and all conclusions based on numeric tables remain unchanged.','affected_artifact':'REPORT.md only; original report preserved','affected_training_tasks':[],'formal_MLP_fits_already_completed':7290,'formal_LR_fits_already_completed':1890,'extra_fits':0,'extra_optimizer_steps':0,'new_detector_forwards':0,'VAE_calls':0,'data_configuration_prediction_statistics_changed':False,'original_protocol_lock_preserved':True,'source_script_sha256':sha(__file__),'report_before_sha256':before,'lines_corrected':count}
    amendments.append(record);(ROOT/'implementation_amendments.json').write_text(json.dumps(amendments,ensure_ascii=False,indent=2),encoding='utf-8')
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8');record['report_after_sha256']=sha(p);(ROOT/'implementation_amendments.json').write_text(json.dumps(amendments,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FPR_DIRECTION_WORDING_CORRECTED',count,'extra_fits=0')
if __name__=='__main__':main()
