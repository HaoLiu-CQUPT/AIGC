from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

from ablation import AblationModel
from inputs import DATASETS, dataset_rows, feature_block, load_scaler, residual_features, transform
from r07_common import CFG, ROOT, dump, lock, sha
from r07_metrics import MEASURES, metrics
from sources import read, verified

RATES = [*MEASURES,'AP']
COUNTS = ['N','real_n','fake_n','TN','FP','FN','TP']


def collect_metrics(labels,scores,groups):
    cells = {}
    for name, mask in groups.items():
        y, score = labels[mask], scores[mask]
        cells[name] = dict(metrics(y,score),AP=average_precision_score(y,score))
    if len(groups)>1:
        cells['MACRO'] = {m:np.mean([cell[m] for name,cell in cells.items() if name!='ALL']) for m in RATES}
    return cells


def validation_score(item, ids, labels, name):
    file = verified(Path(item['task'])/name,item['hashes'][name])
    with np.load(file) as saved:
        assert np.array_equal(saved['index'],ids) and np.array_equal(saved['label'],labels)
        return saved['score']


def external_scores(detector,dataset,ids,residual_valid,features,residual,catalog):
    models = {}
    diagnostics = []
    scalers = {name:load_scaler(name,detector)[1] for name in CFG['scalers']}
    for item in catalog:
        variant,seed = item['variant'],item['seed']
        model = AblationModel(CFG['detectors'][detector],variant,CFG['relative_low_qualities'])
        path = verified(Path(item['task'])/'best_bacc.pt',item['hashes']['best_bacc.pt'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
        models[variant,seed] = model.to('cuda:0').eval()
        if model.alpha is not None:
            diagnostics.append((variant,seed))
    scores = {key:np.full(len(ids),np.nan,dtype=np.float32) for key in models}
    muted = {key:np.full(len(ids),np.nan,dtype=np.float32) for key in diagnostics}
    with torch.inference_mode():
        for offset in range(0,len(ids),512):
            selected = ids[offset:offset+512]
            pixel_ids = residual_valid[selected]
            original = feature_block(features,selected)
            pixels = feature_block(features,selected[pixel_ids],residual) if pixel_ids.any() else None
            for scaler, standardizer in scalers.items():
                h = torch.from_numpy(transform(standardizer,original)).to('cuda:0')
                p = torch.from_numpy(transform(standardizer,pixels)).to('cuda:0') if pixels is not None else None
                for key,model in models.items():
                    if not key[0].startswith(scaler+'_'):
                        continue
                    view = scores[key][offset:offset+len(selected)]
                    if model.pixel:
                        if p is not None:
                            view[pixel_ids] = model(p)[0].cpu().numpy()
                    else:
                        view[:] = model(h)[0].cpu().numpy()
                    if key in muted:
                        muted[key][offset:offset+len(selected)] = model(h,mute_jpeg=True)[0].cpu().numpy()
            if offset%10240==0:
                print('FORWARD',detector,dataset,offset,len(ids),flush=True)
    return scores, muted, diagnostics


def evaluate(detector,dataset,catalog,out):
    rr, valid, folder = dataset_rows(detector,dataset)
    if dataset=='dda_validation':
        valid &= np.array([row['role']=='validation' for row in rr])
    ids = np.flatnonzero(valid)
    labels = np.array([rr[i]['label'] for i in ids])
    residual, residual_valid, receipt = residual_features(detector,dataset)
    if dataset=='dda_validation':
        assert residual_valid[ids].all()
        scores = {(r['variant'],r['seed']):validation_score(r,ids,labels,'validation_predictions_bacc.npz') for r in catalog}
        muted = {(r['variant'],r['seed']):validation_score(r,ids,labels,'validation_predictions_jpeg_muted.npz')
                 for r in catalog if 'validation_predictions_jpeg_muted.npz' in r['hashes']}
    else:
        expected = read(ROOT/'preflight.json')['detectors'][detector]['datasets'][dataset]['features_sha256']
        features = np.load(verified(folder/'features.npy',expected),mmap_mode='r')
        scores,muted,_ = external_scores(detector,dataset,ids,residual_valid,features,residual,catalog)
    candidates = {'ALL':np.ones(len(ids),bool)}
    if dataset!='dda_validation':
        gen = np.array([rr[i]['generator'] for i in ids])
        assert len(set(gen))==(17 if dataset=='a01' else 8)
        candidates.update({name:gen==name for name in sorted(set(gen))})
    exclusions = residual_valid[ids]
    score_arrays = {'index':ids,'label':labels,'residual_valid':exclusions}
    rows, pairs, alpha = [], [], []
    base_metrics = {}
    for item in catalog:
        variant,seed,scaler = item['variant'],item['seed'],item['scaler']
        key = variant,seed
        score = scores[key]
        score_arrays[f'{variant}_{seed}'] = score
        pixel_subset = variant.endswith('_pixel_residual') and not exclusions.all()
        universe = 'residual_common' if pixel_subset else 'default'
        eligible = exclusions if pixel_subset else np.ones(len(ids),bool)
        groups = {name:mask & eligible for name,mask in candidates.items()}
        details = collect_metrics(labels,score,groups)
        keys = dict(detector=detector,dataset=dataset,scaler=scaler,variant=variant,seed=seed,
                    epoch=item['epoch'],scope=universe,threshold_logit=0)
        rows.extend(dict(keys,group=name,**values) for name,values in details.items())
        base_key = (scaler,seed,universe)
        if base_key not in base_metrics:
            ref = next(r for r in catalog if r['reference'] and r['scaler']==scaler and r['seed']==seed)
            base = collect_metrics(labels,scores[ref['variant'],seed],groups)
            base_metrics[base_key] = base,ref['epoch']
            if universe=='residual_common':
                rows.extend(dict(keys,variant=ref['variant'],epoch=ref['epoch'],group=name,**values)
                            for name,values in base.items())
        if not item['reference']:
            base,epoch = base_metrics[base_key]
            for name,values in details.items():
                pairs.append(dict(keys,group=name,reference=f'{scaler}_baseline',reference_epoch=epoch,
                                  **{f'delta_{m}':values.get(m,np.nan)-base[name].get(m,np.nan) for m in [*COUNTS,*RATES]}))
        if key in muted:
            score_arrays[f'{variant}_{seed}_muted'] = muted[key]
            for name, values in collect_metrics(labels,muted[key],groups).items():
                alpha.append(dict(keys,group=name,**values,
                                  **{f'delta_muted_vs_learned_{m}':values[m]-details[name][m] for m in RATES}))
    pd.DataFrame(rows).to_csv(out/f'{dataset}_metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/f'{dataset}_paired.csv',index=False)
    pd.DataFrame(alpha).to_csv(out/f'{dataset}_alpha_muted.csv',index=False)
    np.savez_compressed(out/f'{dataset}_scores.npz',**score_arrays)
    return dict(eligible=len(ids),pixel_common=int(exclusions.sum()),
                residual_failures=receipt['failures'])


def main():
    lock()
    detector = sys.argv[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    freeze = read(ROOT/'development_freeze.json')
    assert freeze['status']=='FROZEN'
    catalog = read(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    catalog = [item for item in catalog if item['detector']==detector]
    out = ROOT/'evaluation'/detector
    out.mkdir(parents=True,exist_ok=True)
    counts = {dataset:evaluate(detector,dataset,catalog,out) for dataset in DATASETS}
    dump(out/'summary.json',dict(status='COMPLETE',detector=detector,models=len(catalog),
                                 dataset='dda_validation_a01_genimage',scope_counts=counts,
                                 files={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.csv','.npz')}))


if __name__=='__main__':
    main()
