from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
R29=ROOT.with_name('R29_jpeg_probability_crossing_20261202')
R30=ROOT.with_name('R30_R29_three_external_20261204')
FIXED='crossing_fixed_train'
ADAPTIVE='crossing_adaptive_test'
RATES=['ACC','AP','BACC','AUC','TNR','TPR','FPR','precision','F1']
COUNTS=['TN','FP','FN','TP']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_verified(folder,name,key='files'):
    receipt=json.loads((folder/'completion.json').read_text())
    assert digest(folder/name)==receipt[key][name]
    return pd.read_csv(folder/name)


def main():
    frames=[]
    for dataset in ('a01','genimage','aiginow','aigibench'):
        folder=R29 if dataset=='a01' else R30/'reports'/dataset
        name='per_seed_generator_metrics.csv' if dataset=='a01' else 'per_seed_group_metrics.csv'
        df=read_verified(folder,name)
        scope='historical_common' if dataset=='a01' else 'paired_main'
        frames.append(df[(df.dataset==dataset)&(df.scope==scope)])
    totals={}
    for dataset in ('synthbuster','chameleon'):
        folders=list((ROOT/'evaluation'/dataset).iterdir())
        assert len(folders)==5
        for folder in folders:
            receipt=json.loads((folder/'completion.json').read_text())
            assert not receipt['failures']
            assert digest(folder/'per_seed_metrics.csv')==receipt['metrics_sha256']
            frames.append(pd.read_csv(folder/'per_seed_metrics.csv').assign(scope='dda_development_disjoint'))
            totals[dataset,folder.name]=receipt['rows']
    metrics=pd.concat(frames,ignore_index=True)
    index=['dataset','scope','detector','group']
    assert not metrics.duplicated(index+['method','seed']).any()
    fixed=metrics[metrics.method==FIXED]
    deltas=[]
    for ref in ('native_full','R05_full_framework','fixed','feature_first',ADAPTIVE):
        baseline=metrics[metrics.method==ref]
        keys=index if ref=='native_full' else index+['seed']
        pair=fixed.merge(baseline,on=keys,suffixes=('','_ref'),validate='many_to_one' if ref=='native_full' else 'one_to_one')
        assert len(pair)==len(fixed)
        np.testing.assert_allclose(pair.N,pair.N_ref,equal_nan=True)
        delta=pair[index+['seed']].copy()
        delta['reference']=ref
        for col in RATES+COUNTS:
            delta['delta_'+col]=pair[col]-pair[col+'_ref']
        deltas.append(delta)
    per_cell=metrics[(metrics.group=='MACRO')|((metrics.dataset=='chameleon')&(metrics.group=='ALL'))]
    cells=per_cell.groupby(['dataset','detector','method'])[RATES].mean().reset_index()
    assert cells.groupby('method').size().eq(30).all()
    output=ROOT/'reports'
    output.mkdir(exist_ok=True)
    files={'per_seed_group_metrics.csv':metrics,'per_seed_group_deltas.csv':pd.concat(deltas),
           'cell_metrics.csv':cells,'overall.csv':cells.groupby('method')[RATES].mean().reset_index(),
           'dataset_metrics.csv':cells.groupby(['dataset','method'])[RATES].mean().reset_index(),
           'detector_metrics.csv':cells.groupby(['detector','method'])[RATES].mean().reset_index()}
    for name,frame in files.items():
        frame.to_csv(output/name,index=False)
    (ROOT/'completion.json').write_text(json.dumps(dict(status='COMPLETE', paired={str(k):v for k,v in totals.items()},
                files={k:digest(output/k) for k in files}),indent=2))


if __name__=='__main__':
    main()
