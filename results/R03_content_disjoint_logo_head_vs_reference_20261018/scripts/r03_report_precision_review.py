"""Editorial formatting of existing numeric results only; no metrics or model fitting."""
import csv,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert json.loads((ROOT/'completion.json').read_text())['status']=='COMPLETE'
    p=ROOT/'REPORT.md';c=ROOT/'core_findings.csv';old=p.read_text(encoding='utf-8');core=c.read_text(encoding='utf-8');mapping={}
    for r in csv.DictReader((ROOT/'seed_mean_paired_deltas.csv').open(encoding='utf-8')):
        v=[float(r[k]) for k in ['delta','low','high']];a=f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]';b=f'{v[0]:+.6f} [{v[1]:+.6f}, {v[2]:+.6f}]'
        if a in old or a in core:
            assert a not in mapping or mapping[a]==b,a
            mapping[a]=b
    new=old.replace('原图重适应把AUC从 B0=','原图重适应的AUC从 B0=').replace(' 提到 Hx_LR=',' 变为 Hx_LR=');neutral_count=old.count('原图重适应把AUC从 B0=')
    newcore=core
    for a,b in mapping.items():new=new.replace(a,b);newcore=newcore.replace(a,b)
    before={p.name:sha(p),c.name:sha(c)}
    for src in [p,c]:
        backup=src.with_name(src.stem+'.before_precision_review'+src.suffix);assert not backup.exists();backup.write_bytes(src.read_bytes())
    record={'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':'final editorial precision review before delivery','reason':'Use neutral wording for adaptation changes, including NPR/FLUX where Hx_LR decreases AUC; display paired intervals to six decimals so the NPR/SD2.1 S_R-D_R lower bound is visible rather than rounding to +0.0000. No numeric result recalculated.','affected_artifacts':['REPORT.md','core_findings.csv (interval strings only)'],'affected_training_tasks':[],'extra_fits':0,'extra_optimizer_steps':0,'data_configuration_prediction_statistics_changed':False,'source_script_sha256':sha(__file__),'before_sha256':before,'interval_strings_formatted':len(mapping),'neutral_wording_lines':neutral_count,'formal_MLP_fits_already_completed':7290,'formal_LR_fits_already_completed':1890}
    am=ROOT/'implementation_amendments.json';records=json.loads(am.read_text());records.append(record);am.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    p.write_text(new,encoding='utf-8');c.write_text(newcore,encoding='utf-8');record['after_sha256']={p.name:sha(p),c.name:sha(c)};am.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REPORT_PRECISION_REVIEW_PASSED',len(mapping),'intervals;',neutral_count,'neutral wording lines; extra_fits=0')
if __name__=='__main__':main()
