import csv

import numpy as np
from run_common import DETECTORS, R10, R21, R25, R29, ROOT, SEEDS, dump, lock, read, sha, verified
from frozen import REFS, bench_manifest, cells, reference_file, score_key


def main():
    lock()
    result=read(R29/'development_freeze.json')
    assert result['status']=='FROZEN' and result['trained_tasks']==15
    selection=verified(R29/'selection_freeze.json',result['selection_sha256'])
    catalog=read(verified(R29/'model_catalog.json',result['catalog_sha256']))
    assert {(r['detector'],r['seed']) for r in catalog}=={(d,s) for d in DETECTORS for s in SEEDS}
    for row in catalog:
        verified(R29/row['task']/'best_bacc.pt',row['files']['best_bacc.pt'])
        verified(R29/'pilot'/row['detector']/'result.json',row['selection_sha256'])
    bench, audit = bench_manifest()
    done=read(R25/'completion.json')
    history=verified(R25/'per_seed_group_metrics.csv',done['files']['per_seed_group_metrics.csv'])
    with history.open() as stream:
        previous={(row['detector'],row['method'],int(row['seed']),row['group']):row for row in csv.DictReader(stream)}
    ids = None
    source = {}
    for detector in DETECTORS:
        path=R25/'evaluation'/detector/'paired_scores_choices.npz'
        source[detector]=sha(path)
        with np.load(path) as old:
            indices=old['index']
            assert len(indices)==done['paired_rows']
            assert np.all(np.diff(indices)>0)
            assert np.array_equal(old['label'],[bench[i]['label'] for i in indices])
            assert ids is None or np.array_equal(indices,ids)
            ids=indices
            groups=np.array([bench[i]['generator'] for i in ids])
            for method,seed in REFS:
                scores=old[score_key(method,seed)]
                for group,metrics in cells(old['label'],scores,groups).items():
                    expected=previous[detector,method,seed,group]
                    assert all(np.isclose(val,float(expected[key]),rtol=0,atol=1e-10)
                               for key,val in metrics.items() if val is not None)
    gen = read(R10/'sample_lock.json')
    scopes={}
    for scope,digest in gen['scope_mask_sha256'].items():
        mask=np.load(verified(R10/'scope_masks'/f'{scope}.npy',digest))
        scopes[scope]=int(mask.sum())
    gen_ids=None
    for detector in DETECTORS:
        with np.load(reference_file('genimage',detector)) as data:
            current=data['index']
            assert len(current)==scopes['dda_development_disjoint']
            assert gen_ids is None or np.array_equal(gen_ids,current)
            assert all(np.isfinite(data[score_key(*key)]).all() for key in REFS)
            gen_ids=current
    dump(ROOT/'scope_lock.json',dict(
         status='LOCKED',r29_training_runs_reused=15,new_training_runs=0,
         r29_catalog_sha256=result['catalog_sha256'],r29_selection_sha256=sha(selection),
         genimage=dict(scopes=scopes,official_rows=gen['rows'],rows=len(gen_ids),manifest_sha256=gen['manifest_sha256']),
         aigibench=dict(official_rows=done['official_rows'],audited_rows=audit['rows'],rows=len(ids),
                        manifest_sha256=audit['manifest_sha256'],scores_sha256=source)))


if __name__=='__main__':
    main()
