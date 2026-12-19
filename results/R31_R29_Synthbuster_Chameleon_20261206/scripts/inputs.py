import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R26 = ROOT.with_name('R26_R21_Synthbuster_Chameleon_20261129')
R29 = ROOT.with_name('R29_jpeg_probability_crossing_20261202')
R30 = ROOT.with_name('R30_R29_three_external_20261204')
PARAMS = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
upstream = json.loads((R30/'code_lock.json').read_text(encoding='utf-8'))['files']
for name in ('run_common.py','frozen.py','external_score.py','summarize_run.py'):
    path = R30/'scripts'/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==upstream[f'scripts/{name}'], path
sys.path.append(str(R30/'scripts'))

from run_common import DETECTORS, SEEDS, dump, read, sha, verified
from frozen import ADAPTIVE, ALIGNED, NATIVE, OLD, REFS, Forwarder, adaptive_score, models_for, paths, scaler_for, score_key


def load_r26(name):
    script=f'scripts/{name}.py'
    path=verified(R26/script,read(R26/'code_lock.json')['files'][script])
    spec=importlib.util.spec_from_file_location(f'r26_{name}',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r26 = load_r26('evaluate')


def lock():
    for name,digest in read(ROOT/'code_lock.json')['files'].items():
        verified(ROOT/name,digest)


@lru_cache(maxsize=2)
def source(dataset):
    completion=read(R26/'completion.json')
    assert completion['status']=='COMPLETE'
    receipt=completion['datasets'][dataset]
    assert receipt==read(R26/dataset/'completion.json')
    records,locked,manifest=r26.sample(dataset)
    assert manifest==receipt['manifest_sha256'] and len(locked)==receipt['locked']
    return records,locked,receipt


def reference(dataset,detector):
    records,locked,receipt=source(dataset)
    name=f'scores/{detector}.npz'
    with np.load(verified(R26/dataset/name,receipt['files'][name])) as saved:
        indices=saved['index']
        assert np.all(np.diff(indices)>0)
        assert len(indices)==receipt['paired'] and np.isin(indices,locked).all()
        assert np.array_equal(saved['label'],[records[i]['label'] for i in indices])
        loaded={key:saved[score_key(*key)] for key in REFS}
    assert all(value.shape==indices.shape and np.isfinite(value).all() for value in loaded.values())
    return records,indices,loaded,receipt


def jobs():
    return [('chameleon','dda',0,2),('chameleon','dda',1,2),('chameleon','fatformer',0,1),
            *(('synthbuster',d,0,1) for d in ('dda','fatformer','c2pclip','rine4','univfd')),
            *(('chameleon',d,0,1) for d in ('c2pclip','rine4','univfd'))]


def out_folder(dataset,detector,part):
    return ROOT/'evaluation'/dataset/detector/f'part{part}'


def check_sources():
    freeze=read(R29/'development_freeze.json')
    assert freeze['status']=='FROZEN' and freeze['trained_tasks']==15
    catalog=read(verified(R29/'model_catalog.json',freeze['catalog_sha256']))
    assert {(row['detector'],row['seed']) for row in catalog}=={(d,s) for d in DETECTORS for s in SEEDS}
    verified(R29/'selection_freeze.json',freeze['selection_sha256'])
    for row in catalog:
        verified(R29/row['task']/'best_bacc.pt',row['files']['best_bacc.pt'])
        verified(R29/'pilot'/row['detector']/'result.json',row['selection_sha256'])
    datasets={}
    for dataset in PARAMS['datasets']:
        for i,detector in enumerate(DETECTORS):
            _,indices,_,receipt=reference(dataset,detector)
            if i==0:
                baseline=indices
                datasets[dataset]={name:receipt[name] for name in
                                   ('manifest_sha256','group','locked','paired','inference_exclusions')}
            assert np.array_equal(baseline,indices)
    return dict(status='LOCKED',frozen_models=15,new_training_runs=0,selection_sha256=freeze['selection_sha256'],
                catalog_sha256=freeze['catalog_sha256'],datasets=datasets)
