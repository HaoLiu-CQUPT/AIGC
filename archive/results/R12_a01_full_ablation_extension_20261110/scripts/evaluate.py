from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from r07_common import CFG, ROOT, dump, lock, rows, sha
from r07_metrics import MEASURES, metrics
from r07_model import Model, input_layout
from sources import development, external, read, verified

COUNTS = ['N','real_n','fake_n','TN','FP','FN','TP']
OLD = 'R05_full_framework'


def prior_metrics(det, dataset, eval_folder):
    dev, _ = development(det)
    if dataset == 'a01':
        summary = read(eval_folder/'summary.json')
        source = verified(eval_folder/'metrics.csv',summary['metrics_sha256'])
    elif det == 'dda':
        folder = dev/'old_validation'/det
        source = verified(folder/'all_references.csv',read(folder/'summary.json')['metrics_sha256'])
    else:
        folder = dev/'development_evaluation'/det
        source = verified(folder/'metrics.csv',read(folder/'summary.json')['metrics_sha256'])
    frame = pd.read_csv(source)
    if dataset != 'a01':
        if 'group' in frame:
            frame = frame[frame.group=='ALL']
        else:
            frame['group'] = 'ALL'
    frame = frame[frame.method.isin(['native_full','native_aligned','single_j80','tcn12_bce',
                                     'R05_frozen_old_framework','r05_legacy_bce'])].copy()
    frame['method'] = frame.method.replace({'R05_frozen_old_framework': OLD, 'r05_legacy_bce': OLD})
    if 'selected_epoch' in frame:
        frame['epoch'] = frame.epoch.fillna(frame.selected_epoch).fillna(0)
    assert len(frame)==(209 if dataset=='a01' else 11)
    frame['dataset'] = dataset
    frame['threshold_logit'] = 0
    return frame[['dataset','detector','method','seed','epoch','group','threshold_logit',*COUNTS,*MEASURES]]


def infer(det, item, h, good):
    task, hashes = Path(item['task']), item['hashes']
    method = item['method']
    qualities, slots = input_layout(method, CFG['qualities'], CFG['relative_low_qualities'])
    net = Model(CFG['detectors'][det],method,qualities)
    net.load_state_dict(torch.load(verified(task/'best_bacc.pt',hashes['best_bacc.pt']),map_location='cpu')['state_dict'])
    net.to('cuda:0').eval()
    scaler = joblib.load(verified(task/'scaler.joblib',hashes['scaler.joblib']))

    def forward(ix):
        a = np.asarray(h[np.ix_(ix,slots)])
        x = scaler.transform(a.reshape(-1,a.shape[-1])).reshape(a.shape).astype('float32')
        return net(torch.from_numpy(x).to('cuda:0'))[0].cpu().numpy()

    with torch.inference_mode():
        score = np.concatenate([forward(ix) for ix in np.array_split(good,(len(good)+511)//512)])
        assert np.allclose(score[:16],forward(good[:16]),rtol=2e-5,atol=2e-5)
    return score


def checked_metrics(y, score):
    m = metrics(y,score)
    counts = np.bincount(2*y+(score>0),minlength=4)
    assert np.array_equal(counts,[m[k] for k in ('TN','FP','FN','TP')])
    nf, nr = m['fake_n'], m['real_n']
    auc = (rankdata(score)[y==1].sum()-nf*(nf+1)/2)/(nr*nf)
    assert abs(m['AUC']-auc)<2e-12
    return m


def evaluate(dataset, det, catalog, out):
    dev, _ = development(det)
    manifest, valid_file, feature_folder, eval_folder = external(det)
    if dataset == 'dda_validation':
        manifest, valid_file = dev/'data_manifest.jsonl', dev/'common_valid.npy'
        digest = read(dev/'sample_lock.json')['manifest_sha256']
    elif det == 'dda':
        digest = read(Path(CFG['r09_a01'])/'sample_lock.json')['manifest_sha256']
    else:
        digest = read(dev/'sample_lock.json')['external_manifest_sha256']
    rr = rows(verified(manifest,digest))
    valid = np.load(valid_file)
    assert valid.all()
    if dataset == 'dda_validation':
        valid &= np.array([r['role']=='validation' for r in rr])
    good = np.flatnonzero(valid)
    labels = np.array([rr[i]['label'] for i in good])
    groups = {'ALL': np.ones(len(good),bool)}
    if dataset == 'a01':
        gen = np.array([rr[i]['generator'] for i in good])
        groups.update({g: gen==g for g in sorted(set(gen))})
        assert len(groups)==18 and len(good)==152581
        meta = read(feature_folder/'completion.json')
        h = np.load(verified(feature_folder/'features.npy',meta['features_sha256']),mmap_mode='r')
    else:
        assert len(good)==5000
    refs = prior_metrics(det,dataset,eval_folder)
    for r in refs[refs.group!='MACRO'].itertuples():
        y = labels[groups[r.group]]
        assert (len(y),int((y==0).sum()),int((y==1).sum()))==(r.N,r.real_n,r.fake_n)
    records = []
    for item in catalog:
        method, seed = item['method'], item['seed']
        if item['reused']:
            recorded = refs[(refs.method==method)&(refs.seed==seed)]
            assert len(recorded)==len(groups)+(dataset=='a01') and set(recorded.epoch)=={item['epoch']}
            continue
        if dataset == 'dda_validation':
            predictions = Path(item['task'])/'validation_predictions_bacc.npz'
            with np.load(verified(predictions,item['hashes'][predictions.name])) as saved:
                assert np.array_equal(saved['label'],labels) and np.array_equal(saved['index'],good)
                score = saved['score']
        else:
            score = infer(det,item,h,good)
        np.save(out/f'{dataset}_{method}_seed{seed}_scores.npy',score)
        group_metrics = [dict(dataset=dataset,detector=det,method=method,seed=seed,epoch=item['epoch'],
                              group=g,threshold_logit=0,**checked_metrics(labels[mask],score[mask]))
                         for g,mask in groups.items()]
        if dataset == 'a01':
            macro = dict(group_metrics[0],group='MACRO')
            macro.update({k:float(np.mean([r[k] for r in group_metrics[1:]])) for k in MEASURES})
            macro.update(dict.fromkeys(COUNTS))
            group_metrics.append(macro)
        records.extend(group_metrics)
        print('EVALUATED',dataset,det,method,seed,flush=True)
    all_metrics = pd.concat([refs,pd.DataFrame(records)],ignore_index=True)
    lookup = all_metrics.set_index(['method','seed','group'],verify_integrity=True)
    differences = []
    for r in all_metrics.to_dict('records'):
        method, seed, g = r['method'],r['seed'],r['group']
        if seed==0:
            continue
        controls = [OLD if b=='R05_frozen_old_framework' else b for b in CFG['paired_controls'].get(method,[])]
        for reference in dict.fromkeys(['native_full',OLD,*controls]):
            if method==reference:
                continue
            base = lookup.loc[(reference,0 if reference=='native_full' else seed,g)]
            differences.append(dict(dataset=dataset,detector=det,method=method,seed=seed,group=g,
                                    reference=reference,**{'delta_'+k:r[k]-base[k] for k in MEASURES+COUNTS}))
    assert len(all_metrics)==41*(19 if dataset=='a01' else 1)
    all_metrics.to_csv(out/f'{dataset}_metrics.csv',index=False)
    pd.DataFrame(differences).to_csv(out/f'{dataset}_differences.csv',index=False)
    return len(all_metrics)


def main():
    lock()
    det = sys.argv[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    freeze = read(ROOT/'development_freeze.json')
    catalog = read(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    catalog = [r for r in catalog if r['detector']==det]
    assert len(catalog)==36
    out = ROOT/'evaluation'/det
    out.mkdir(parents=True,exist_ok=True)
    counts = {dataset:evaluate(dataset,det,catalog,out) for dataset in ['dda_validation','a01']}
    hashes = {path.name:sha(path) for path in out.glob('*.csv')}
    dump(out/'summary.json',dict(status='COMPLETE',detector=det,dataset='A01_and_DDA_validation',
                                 models=36,scope_counts={'a01':152581,'dda_validation':5000},
                                 metric_rows=counts,files=hashes,new_metrics_independently_recomputed=True))


if __name__ == '__main__':
    main()
