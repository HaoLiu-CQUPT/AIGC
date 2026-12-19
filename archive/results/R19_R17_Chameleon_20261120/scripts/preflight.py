from pathlib import Path
import shutil

from inputs import UPSTREAM, read, verified
from r07_common import CFG, ROOT, dump, lock, sha


def main():
    lock()
    original = read(UPSTREAM/'config.json')
    for name in ('detectors','seeds','qualities','relative_low_qualities','quality_gap_multipliers','ablations','jpeg'):
        assert CFG[name]==original[name]
    for name in ('ablation.py','r07_model.py','r07_metrics.py','gen_adapter.py'):
        assert sha(ROOT/'scripts'/name)==sha(UPSTREAM/'scripts'/name)
    assert read(UPSTREAM/'completion.json')['status']=='COMPLETE'
    freeze = read(UPSTREAM/'development_freeze.json')
    assert freeze['status']=='FROZEN' and freeze['trained_tasks']==360
    catalog = read(verified(UPSTREAM/'model_catalog.json',freeze['catalog_sha256']))
    catalog = [item for item in catalog if item['scaler']=='r16']
    assert len(catalog)==195
    sources, training = {}, []
    for detector in CFG['detectors']:
        models = [item for item in catalog if item['detector']==detector]
        assert {(r['variant'],r['seed']) for r in models}=={
            (v,s) for v in ['r16_baseline',*CFG['variants']] for s in CFG['seeds']
        }
        scalers = {r['hashes']['scaler.joblib'] for r in models}
        assert len(models)==39 and len(scalers)==1
        for item in models:
            task = Path(item['task'])
            for fname in ('best_bacc.pt','scaler.joblib','result.json','history.csv'):
                verified(task/fname,item['hashes'][fname])
            result = read(task/'result.json')
            assert result['status']=='COMPLETE' and result['selections']['bacc']['epoch']==item['epoch']
            training.append(dict(detector=detector,variant=item['variant'],seed=item['seed'],epoch=item['epoch'],
                                 upstream_task=str(task),training=result))
        entry = models[0]
        sources[detector] = dict(scaler={'path':str(Path(entry['task'])/'scaler.joblib'),'sha256':scalers.pop()})
    audit = read(ROOT/'audit_lock.json')
    estimated = audit['rows']*17*sum(CFG['detectors'].values())*4
    assert shutil.disk_usage(ROOT).free>estimated+2*1024**3
    dump(ROOT/'model_catalog.json',catalog)
    dump(ROOT/'reused_training.json',training)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN',models=len(catalog),
                                             catalog_sha256=sha(ROOT/'model_catalog.json'),
                                             upstream_catalog_sha256=freeze['catalog_sha256']))
    dump(ROOT/'preflight.json',dict(status='PASSED',detectors=sources,models=len(catalog),
                                   feature_bytes_upper=estimated))
    print('FROZEN_MODELS_VERIFIED',len(catalog),flush=True)


if __name__=='__main__':
    main()
