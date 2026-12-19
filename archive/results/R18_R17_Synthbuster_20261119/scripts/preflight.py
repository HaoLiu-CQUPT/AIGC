from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np

from inputs import R15, R17, read, source_rows, verified
from r07_common import CFG, ROOT, dump, lock, rows, sha


def main():
    lock()
    r15 = read(R15/'config.json')
    r17 = read(R17/'config.json')
    assert CFG['synthbuster']==r15['synthbuster']
    assert all(CFG[key]==r17[key] for key in ('baseline','detectors','seeds','qualities',
                                             'relative_low_qualities','ablations','quality_gap_multipliers','jpeg'))
    assert all(CFG[key]==r15[key] for key in ('detectors','qualities','jpeg'))
    for name in ('r07_model.py','ablation.py','r07_metrics.py','gen_adapter.py'):
        assert sha(ROOT/'scripts'/name)==sha(R17/'scripts'/name)
    assert read(R15/'completion.json')['status']==read(R17/'completion.json')['status']=='COMPLETE'
    samples = read(R15/'sample_lock.json')
    refs = read(R15/'reference_lock.json')
    records, scopes = source_rows()
    inference = rows(verified(R15/'inference_manifest.jsonl',refs['inference_manifest_sha256']))
    assert len(records)==len(inference)==10000
    assert all(all(a[k]==b[k] for k in ('id','file_sha256','aligned_pixel_sha256'))
               for a,b in zip(records,inference))
    assert len({r['id'] for r in records})==len(records)
    assert all(Path(r['source_path']).is_file() and Path(r['source_path']).is_relative_to(CFG['synthbuster'])
               for r in records)
    groups = defaultdict(Counter)
    for r in records:
        assert r['label']==int(r['generator']!='RAISE-1k') and r['decode_ok']
        groups[r['prompt_id']][r['generator']] += 1
    assert len(groups)==1000 and len({frozenset(g.items()) for g in groups.values()})==1
    generators = sorted(set(next(iter(groups.values())))-{'RAISE-1k'})
    assert len(generators)==9 and all(n==1 for n in next(iter(groups.values())).values())

    frozen = read(R17/'development_freeze.json')
    assert frozen['status']=='FROZEN' and frozen['trained_tasks']==360
    catalog = read(verified(R17/'model_catalog.json',frozen['catalog_sha256']))
    saved = [item for item in catalog if item['scaler']=='r16']
    assert len(saved)==195
    training = []
    detectors = {}
    for detector, dim in CFG['detectors'].items():
        folder = R15/'features'/detector
        meta = read(folder/'completion.json')
        assert meta['model_unchanged'] and meta['N']==len(records) and meta['valid']==len(records)
        features = np.load(verified(folder/'features.npy',meta['features_sha256']),mmap_mode='r')
        logits = np.load(verified(folder/'logits.npy',meta['logits_sha256']),mmap_mode='r')
        assert features.shape==(len(records),14,dim) and logits.shape==(len(records),15)
        assert np.isfinite(logits).all()
        verified(folder/'contract.json',meta['contract_sha256'])
        models = [item for item in saved if item['detector']==detector]
        variants = {'r16_baseline', *CFG['variants']}
        assert {(item['variant'],item['seed']) for item in models}=={(v,s) for v in variants for s in CFG['seeds']}
        assert len(models)==39 and len({r['hashes']['scaler.joblib'] for r in models})==1
        for item in models:
            task = Path(item['task'])
            for name in ('best_bacc.pt','scaler.joblib','result.json','history.csv'):
                verified(task/name,item['hashes'][name])
            result = read(task/'result.json')
            assert result['status']=='COMPLETE' and result['selections']['bacc']['epoch']==item['epoch']
            training.append(dict(detector=detector,variant=item['variant'],seed=item['seed'],epoch=item['epoch'],
                                 source_task=str(task),training=result))
        standardizer = models[0]
        path = str(Path(standardizer['task'])/'scaler.joblib')
        detectors[detector] = dict(
            datasets={'synthbuster':dict(length=len(records),manifest_sha256=samples['manifest_sha256'])},
            features_sha256=meta['features_sha256'],logits_sha256=meta['logits_sha256'],
            contract_sha256=meta['contract_sha256'],
            scaler=dict(path=path,sha256=standardizer['hashes']['scaler.joblib']))
        print('PREFLIGHT',detector,len(models),flush=True)
    required_bytes = len(records)*8*sum(CFG['detectors'].values())*4
    assert shutil.disk_usage(ROOT).free > required_bytes + 1024**3
    dump(ROOT/'model_catalog.json',saved)
    dump(ROOT/'reused_training.json',training)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN',models=len(saved),  
                                             catalog_sha256=sha(ROOT/'model_catalog.json'),
                                             upstream_catalog_sha256=frozen['catalog_sha256']))
    dump(ROOT/'preflight.json',dict(status='PASSED',detectors=detectors,generators=generators,
                                   scopes={key:int(mask.sum()) for key,mask in scopes.items()},
                                   manifest_sha256=samples['manifest_sha256']))


if __name__=='__main__':
    main()
