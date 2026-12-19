"""Revalidate readonly inputs and every actual outer model on legal DEV records."""
from common import *
import shutil, subprocess, platform

def main():
    start=time.time()
    inputs={}
    for name in ['historical_before.csv','base_detector_dependency_audit.csv']:
        for r in csvread(PRIOR/name):
            if r.get('path') and r.get('sha256'):inputs[r['path']]=r['sha256']
    for r in csvread(PRIOR/'model_catalog.csv'):
        for key in ['model','scaler','threshold_source']:inputs[r[key]]=r[key+'_sha256']
    # Includes the original A01 DDA fits and their complete saved fitting evidence.
    for r in csvread(PRIOR/'artifact_sha256.csv'):
        name=r.get('path',r.get('relative_path',''))
        if name.startswith('dda_dev/'):
            inputs[str(PRIOR/name)]=r['sha256']
    import concurrent.futures
    def check(item):
        path,expected=item;actual=sha(path)
        assert actual==expected,'Historical dependency changed: '+path
        return {'path':path,'sha256':actual,'expected':expected,'equal':True,'bytes':Path(path).stat().st_size}
    validated=[]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for i,row in enumerate(pool.map(check,inputs.items())):
            validated.append(row)
            if i%1000==0:print('READONLY_HASH',i,len(inputs),flush=True)
    csvwrite(ROOT/'readonly_before.csv',validated)
    for name in ['model_catalog.csv','model_freeze.json','b0_threshold_catalog.csv','threshold_validation.csv','evidence_read.json','implementation_amendments.json']:
        shutil.copy2(PRIOR/name,ROOT/('prior_'+name))
    import a01_models as models
    import a01_reload as replay
    import numpy as np
    rows=[];thresholds=[]
    catalog=models.catalogue()
    assert len(catalog)==320
    assert models.sha(PRIOR/'model_catalog.csv')==json.loads((PRIOR/'model_freeze.json').read_text())['model_catalog_sha256']
    for det in DETECTORS:
        ids,folds,early,H,outer,source=models.dev_data(det)
        for row in [r for r in catalog if r['detector']==det]:
            model=Path(row['model']);method=row['method'];of=row['outer_fold']
            if method=='Hx_LR':check=replay.linear(model,H,ids,outer,of)
            else:check=replay.neural(model,method,H[:,SLOTS[method]],ids,folds,early,outer,of,source)
            inner=models.read(row['threshold_source'])
            real=inner.loc[inner.label==0,'score'].to_numpy()
            threshold=models.threshold(real)
            assert abs(threshold-row['threshold'])<=1e-12
            assert set(inner.id)==set(ids.id[outer!=of])
            rows.append({**row,**check});thresholds.append({**row,'recovered_threshold':threshold,'equal':True})
        print('OUTER_REPLAY',det,len(rows),flush=True)
    assert catalog==models.read(PRIOR/'model_catalog.csv').to_dict('records')
    shutil.copy2(PRIOR/'model_catalog.csv',ROOT/'model_catalog.csv')
    csvwrite(ROOT/'outer_reload_validation.csv',rows)
    csvwrite(ROOT/'threshold_validation.csv',thresholds)
    assert sha(ROOT/'model_catalog.csv')==sha(PRIOR/'model_catalog.csv')
    dump(ROOT/'model_freeze.json',{'status':'PASSED','outer_models_reloaded_now':320,
         'all_DEV_binary_predictions_exact':True,'all_own_training_scalers_exact':True,
         'all_thresholds_recovered_from_own_inner_OOF':True,
         'model_catalog_sha256':sha(ROOT/'model_catalog.csv'),'readonly_files':len(validated),
         'prior_all_240_DDA_fit_reload_evidence':str(PRIOR/'dda_all_fit_reload_validation.csv'),
         'seconds':time.time()-start,'test_performance_computed':False})
    dump(ROOT/'environment.json',{'host':platform.node(),'python':sys.version,
         'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv']).decode(),
         'disk':shutil.disk_usage(ROOT)._asdict(),'cpu_count':os.cpu_count(),'load':os.getloadavg()})
    print('VERIFICATION_COMPLETE',time.time()-start,flush=True)

if __name__=='__main__':main()
