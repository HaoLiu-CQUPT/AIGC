from r07_common import CFG,ROOT,metadata,verified,sha,dump,lock,utc
from jobs import upstream,runner,verify_stage
from bank import plan,signature
from shared import DA,dataset_inputs
from statistics_r21 import COUNTS,RATES,classify_metrics
import numpy as np
import pandas as pd
import traceback,time,fcntl
from pathlib import Path

def state(stage,**kw):
    dump(ROOT/'dev_status.json',dict(stage=stage,UTC=utc(),**kw))

def check_banks():
    while not (ROOT/'banks_complete.json').exists():
        s=metadata(ROOT/'status.json')
        assert not s['failures'] and s['stage']!='BANKS_FAILED',s
        state('WAITING_FOR_BANKS',remaining=len(s['pending'])+len(s['active']))
        time.sleep(30)
    state('VERIFYING_BANKS')
    for file,h in metadata(ROOT/'banks_complete.json')['files'].items():
        record=metadata(verified(ROOT/file,h))
        assert record['rows']==record['done'] and record['selection']==sha(ROOT/'selection_freeze.json')
        for n,digest in record['files'].items():
            verified((ROOT/file).parent/n,digest)
    dump(ROOT/'bank_verification.json',dict(UTC=utc(),sha256=sha(ROOT/'banks_complete.json')))

def freeze():
    history=upstream(Path(CFG['r29']),'report')
    catalog,statistics,differences,epochs,selection=[],[],[],[],{}
    metrics_list=[*COUNTS,*RATES]
    for detector,opts in plan.items():
        records,valid,_,_,receipt=dataset_inputs(detector,DA)
        indices=np.flatnonzero(valid & np.asarray([r['role']=='validation' for r in records]))
        labels=np.asarray([records[i]['label'] for i in indices])
        path=ROOT/'banks'/detector/'val_0'
        assert np.array_equal(indices,np.load(path/'index.npy'))
        audit=np.load(path/'audit.npy')
        raw=history.development_baselines(detector,records,indices,labels)
        scores={('native_full',0):audit['native_logit'][:,0],**{k:v for k,v in raw.items() if k[0]==history.OLD}}
        for j,key in enumerate(opts):
            assert np.array_equal(audit['native_logit'][:,0],audit['native_logit'][:,j])
            for seed in CFG['seeds']:
                folder=ROOT/'tasks'/detector/f'{key}_seed{seed}'
                record=metadata(folder/'result.json')
                assert record['status']=='COMPLETE' and record['selection_sha256']==signature(detector,key)
                assert record['manifest']==receipt['manifest_sha256'] and record['crossing_d']==opts[key]['d']
                assert (record['train_images'],record['val_images'])==(50000,5000)
                for name,digest in record['files'].items():verified(folder/name,digest)
                with np.load(folder/'validation.npz') as saved:
                    assert np.array_equal(saved['index'],indices) and np.array_equal(saved['label'],labels)
                    assert np.array_equal(saved['q'],audit['q'][:,j])
                    scores[key,seed]=saved['score']
                epochs.append(pd.read_csv(folder/'history.csv').assign(detector=detector,variant=key,seed=seed))
                catalog.append(dict(record,task=folder.relative_to(ROOT).as_posix()))
        metrics={key:classify_metrics(labels,logits) for key,logits in scores.items()}
        # Balanced validation set: sum of correct counts gives exact three-seed BACC ordering.
        def rank(k):
            return sum(int(metrics[k,s]['TN'])+int(metrics[k,s]['TP']) for s in CFG['seeds'])
        chosen=max((k for k in opts if k!='d09'),key=lambda k:(rank(k),-opts[k]['d']))
        selection[detector]=dict(d09='d09',larger_d=chosen)
        for (method,seed),values in metrics.items():
            extra={}
            if method in opts:
                fallback=audit['start'][:,list(opts).index(method)]==0
                extra=dict(d=opts[method]['d'],selected=method in selection[detector].values(),
                           fallback_real=int(fallback[labels==0].sum()),fallback_fake=int(fallback[labels==1].sum()))
                refs=[('native_full',0),(history.OLD,seed)]
                if method!='d09':refs.append(('d09',seed))
                for ref,rs in refs:
                    base=metrics[ref,rs]
                    differences.append(dict(detector=detector,method=method,seed=seed,reference=ref,reference_seed=rs,
                        **{f'delta_{k}':values[k]-base[k] for k in metrics_list}))
            statistics.append(dict(detector=detector,method=method,seed=seed,**extra,**values))
    assert len(catalog)==87
    dump(ROOT/'model_catalog.json',catalog)
    measures,delta=pd.DataFrame(statistics),pd.DataFrame(differences)
    means=measures.groupby(['detector','method'],as_index=False)[metrics_list].mean()
    comparison=means.merge(measures[measures.d.notna()][['detector','method','d','selected','fallback_real','fallback_fake']].drop_duplicates(),on=['detector','method'])
    assert len(comparison)==29 and comparison.selected.sum()==10
    frames={
        'training_details.csv':pd.DataFrame([{k:v for k,v in row.items() if k not in ('files','validation_metrics')} for row in catalog]),
        'epoch_metrics.csv':pd.concat(epochs),'development_per_seed_metrics.csv':measures,
        'development_per_seed_paired_differences.csv':delta,'development_seed_mean_metrics.csv':means,
        'development_seed_mean_paired_differences.csv':delta.groupby(['detector','method','reference'],as_index=False)[[f'delta_{k}' for k in metrics_list]].mean(),
        'candidate_comparison.csv':comparison.sort_values(['detector','d'])}
    for name,frame in frames.items():frame.to_csv(ROOT/name,index=False)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN',UTC=utc(),trained_tasks=len(catalog),chosen=selection,
         catalog_sha256=sha(ROOT/'model_catalog.json'),selection_freeze_sha256=sha(ROOT/'selection_freeze.json'),
         dev_lock_sha256=sha(ROOT/'dev_lock.json'),files={n:sha(ROOT/n) for n in frames}))

if __name__=='__main__':
    with (ROOT/'dev.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock()
        verify_stage('dev')
        runner.state=state
        try:
            check_banks()
            jobs=[runner.task(f'train_{d}_{k}','train.py',[d,k],f'training_summary_{d}_{k}.json')
                  for j in range(max(map(len,plan.values()))) for d,opts in plan.items() for k in list(opts)[j:j+1]]
            runner.run_group('TRAINING',jobs)
            if not (ROOT/'development_freeze.json').exists():freeze()
            state('DEVELOPMENT_FROZEN')
        except Exception:
            state('FAILED',error=traceback.format_exc())
            raise
