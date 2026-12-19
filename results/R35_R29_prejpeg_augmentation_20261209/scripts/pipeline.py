"""Run development, compare both arms, and freeze all 30 chosen checkpoints."""

import fcntl
import importlib.util
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified
from shared import DA, R21, dataset_inputs
from feature_cache import pilot_for
from statistics_r21 import COUNTS, RATES, classify_metrics


def upstream(root, script):
    relative = f'scripts/{script}.py'
    path = verified(root/relative,metadata(root/'code_lock.json')['files'][relative])
    spec = importlib.util.spec_from_file_location(f'{root.name}_{script}',path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


runner = upstream(R21,'pipeline')


def wait_for_pilot():
    for name,digest in metadata(ROOT/'pilot_code_lock.json')['files'].items():
        verified(ROOT/name,digest)
    while True:
        status=metadata(ROOT/'pilot_status.json') if (ROOT/'pilot_status.json').exists() else {}
        if status.get('stage')=='PILOT_COMPLETE':
            break
        pid=(ROOT/'pilot.pid').read_text().strip()
        assert (Path('/proc')/pid/'cmdline').exists(),status
        runner.state('WAITING_FOR_NATIVE_PILOT')
        time.sleep(8)
    history=Path(CFG['r29'])
    locks={}
    for detector in CFG['detectors']:
        result,signature=pilot_for(detector)
        previous=history/'pilot'/detector/'curves.npz'
        old=metadata(previous.with_name('result.json'))
        with np.load(verified(previous,old['curves_sha256'])) as a, np.load(ROOT/'pilot'/detector/'curves.npz') as b:
            assert np.array_equal(a['index'], b['index']) and np.array_equal(a['label'],b['label'])
        assert result['fit_groups']==old['fit_groups'] and result['audit_groups']==old['audit_groups']
        locks[detector]={k:result[k] for k in ('d','initial_quality','qualities','preprocessing')}
        locks[detector]['sha256']=signature
    dump(ROOT/'selection_freeze.json',dict(UTC=utc(),status='FROZEN',detectors=locks))


def freeze():
    history = upstream(Path(CFG['r29']),'report')
    catalog, statistics, differences, epochs = [], [], [], []
    for detector in CFG['detectors']:
        result,signature=pilot_for(detector)
        records,valid,_,_,receipt=dataset_inputs(detector,DA)
        indices=np.flatnonzero(valid & np.asarray([r['role']=='validation' for r in records]))
        labels=np.asarray([records[i]['label'] for i in indices])
        stored=ROOT/'development_cache'/detector/'validation_adaptive'
        features=metadata(stored/'completion.json')
        assert features['selection_sha256']==signature and features['adaptive'] and not features['augmented']
        audit=np.load(verified(stored/'audit.npy',features['audit_sha256']),mmap_mode='r')
        assert np.array_equal(audit['index'],indices)
        raw=history.development_baselines(detector,records,indices,labels)
        scores = {('native_full',0):audit['native_logit'],**{
            key:value for key,value in raw.items() if key[0]==history.OLD}}
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                folder=ROOT/'tasks'/detector/f'{variant}_seed{seed}'
                record=metadata(folder/'result.json')
                assert record['status']=='COMPLETE' and record['selection_sha256']==signature
                assert (record['train_images'],record['val_images'])==(50000,5000)
                assert record['manifest']==receipt['manifest_sha256']
                for name,digest in record['files'].items():
                    verified(folder/name,digest)
                with np.load(folder/'validation.npz') as saved:
                    assert np.array_equal(saved['index'],indices) and np.array_equal(saved['label'],labels)
                    assert np.array_equal(saved['q'],audit['q'])
                    scores[variant,seed]=saved['score']
                epochs.append(pd.read_csv(folder/'history.csv').assign(detector=detector,variant=variant,seed=seed))
                catalog.append(dict(record,task=folder.relative_to(ROOT).as_posix()))
        metrics={key:classify_metrics(labels,logits) for key,logits in scores.items()}
        for (method,seed), values in metrics.items():
            statistics.append(dict(detector=detector,method=method,seed=seed,**values))
            if method in CFG['variants']:
                keys=[('native_full',0),(history.OLD,seed)]
                if method=='native_aug':
                    keys.append(('native_clean',seed))
                for ref,ref_seed in keys:
                    baseline=metrics[ref,ref_seed]
                    differences.append(dict(detector=detector,method=method,seed=seed,reference=ref,
                                            reference_seed=ref_seed,**{f'delta_{k}':values[k]-baseline[k]
                                                                      for k in (*COUNTS,*RATES)}))
    catalog_path=ROOT/'model_catalog.json'
    dump(catalog_path,catalog)
    products=('training_details.csv','epoch_metrics.csv','development_per_seed_metrics.csv',
              'development_per_seed_paired_differences.csv','development_seed_mean_metrics.csv',
              'development_seed_mean_paired_differences.csv')
    measures,delta=pd.DataFrame(statistics),pd.DataFrame(differences)
    frames=(
        pd.DataFrame([{k:v for k,v in row.items() if k not in ('files','validation_metrics')} for row in catalog]),
        pd.concat(epochs),measures,delta,
        measures.groupby(['detector','method'],as_index=False)[[*COUNTS,*RATES]].mean(),
        delta.groupby(['detector','method','reference'],as_index=False)[[f'delta_{k}' for k in (*COUNTS,*RATES)]].mean(),
    )
    for name,frame in zip(products,frames):
        frame.to_csv(ROOT/name,index=False)
    dump(ROOT/'development_freeze.json',dict(
        status='FROZEN',UTC=utc(),trained_tasks=len(catalog),catalog_sha256=sha(catalog_path),
        selection_freeze_sha256=sha(ROOT/'selection_freeze.json'),
        files={name:sha(ROOT/name) for name in products}))


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (ROOT/'launch.json').exists():
            dump(ROOT/'launch.json',dict(pid=os.getpid(),UTC=utc(),code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            if not (ROOT/'selection_freeze.json').exists():
                wait_for_pilot()
            jobs=[runner.task(f'train_{d}','train.py',[d],f'training_summary_{d}.json') for d in CFG['detectors']]
            runner.run_group('DEVELOPMENT',jobs)
            if not (ROOT/'development_freeze.json').exists():
                freeze()
            runner.state('DEVELOPMENT_FROZEN')
        except Exception:
            error=traceback.format_exc()
            dump(ROOT/'failure.json',dict(UTC=utc(),traceback=error))
            runner.state('DEVELOPMENT_FAILED',traceback=error)
            raise


if __name__=='__main__':
    main()
