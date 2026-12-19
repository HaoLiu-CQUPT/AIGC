"""Delivery-only correction: nested reference manifests are ordinary artifacts."""
import time,shutil
from r01_common import *
def main():
    check_lock();print('DELIVERY_RESEAL_BEGIN_NO_EXPERIMENT_REEXECUTION',flush=True)
    old=read(ROOT/'artifact_sha256.csv');old_digest=sha(ROOT/'artifact_sha256.csv')
    initial=ROOT/'artifact_sha256.initial.csv';assert not initial.exists();shutil.copy2(ROOT/'artifact_sha256.csv',initial)
    target=ROOT/'scripts/r01_finalize.py';before=sha(target);backup=ROOT/'scripts/r01_finalize.py.before_manifest_fix.txt';shutil.copy2(target,backup)
    text=target.read_text(encoding='utf-8');original="p.name not in ['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json']"
    replacement="p.relative_to(ROOT).as_posix() not in ['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json']"
    assert text.count(original)==1;target.write_text(text.replace(original,replacement),encoding='utf-8')
    amendments=ROOT/'implementation_amendments.json';shutil.copy2(amendments,ROOT/'implementation_amendments.initial.json')
    a=json.loads(amendments.read_text(encoding='utf-8'));a.append({'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':'delivery manifest only, after all experimental results and reload checks completed','file':'scripts/r01_finalize.py','before_sha256':before,'after_sha256':sha(target),'reason':'Exclude only root manifest paths; reference_E00/artifact_sha256.csv is a normal input artifact and must be hashed.','original_source_preserved':str(backup.relative_to(ROOT)),'original_training_code_lock_retained':True,'training_or_configuration_or_predictions_or_statistics_changed':False,'extra_detector_forwards':0,'extra_VAE_calls':0,'extra_model_fits':0})
    dump(amendments,a)
    changed={'scripts/r01_finalize.py','implementation_amendments.json'};verified=0
    for r in old.itertuples():
        if r.path not in changed:assert sha(ROOT/r.path)==r.sha256,r.path;verified+=1
    assert (ROOT/'reference_E00/artifact_sha256.csv').is_file()
    dump(ROOT/'delivery_manifest_repair.json',{'status':'PASSED','initial_manifest_sha256':old_digest,'initial_manifest_rows':len(old),'unchanged_original_artifacts_verified':verified,'previously_unlisted_reference':'reference_E00/artifact_sha256.csv','reference_manifest_sha256':sha(ROOT/'reference_E00/artifact_sha256.csv'),'configuration_changed':False,'model_or_prediction_or_metric_changes':False,'extra_detector_forwards':0,'extra_VAE_calls':0,'extra_fits':0,'purpose':'complete delivery manifest only; original training/extraction lock is retained and source-only amendment is explicit'})
    rows=[]
    excluded={'artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json'}
    for p in sorted(ROOT.rglob('*')):
        rel=p.relative_to(ROOT).as_posix()
        if p.is_file() and '__pycache__' not in p.parts and rel not in excluded:rows.append({'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)})
    pd.DataFrame(rows).to_csv(ROOT/'artifact_sha256.csv',index=False)
    dump(ROOT/'artifact_manifest.json',{'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'manifest_sha256':sha(ROOT/'artifact_sha256.csv'),'excluded':sorted(excluded),'exclusion_scope':'root paths only; nested historical reference manifests included','delivery_repair':'delivery_manifest_repair.json'})
    # This log is included in the manifest; do not print after sealing.
if __name__=='__main__':main()
