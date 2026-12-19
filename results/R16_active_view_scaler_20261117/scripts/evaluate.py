from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import torch

from preflight import R10, R13, R14, VARIANT, reference_catalog
from r07_common import CFG, ROOT, dump, lock, rows, sha
from r07_metrics import MEASURES, metrics
from r07_model import Model, input_layout
from sources import R11_DETECTORS, development, external, read, verified

COUNTS = ['N', 'real_n', 'fake_n', 'TN', 'FP', 'FN', 'TP']
RATES = [*MEASURES, 'AP']
NATIVE = 'native_full'
R05 = 'R05_full_framework'
NEW = 'refit_active_scaler'
REFS = [VARIANT, NATIVE, R05]
SCOPES = {'dda_validation': ('dda_validation', 5000, 0),
          'a01': ('historical_common', 152581, 17),
          'genimage': ('dda_development_disjoint', 99991, 8)}


def inputs(det, dataset, digest):
    if dataset == 'dda_validation':
        base, _ = development(det)
        rr = rows(verified(base/'data_manifest.jsonl', digest['train_manifest_sha256']))
        valid = np.load(base/'common_valid.npy')
        assert valid.all()
        return rr, valid & np.array([r['role']=='validation' for r in rr]), None
    if dataset == 'a01':
        manifest, valid_path, folder, _ = external(det)
        rr = rows(verified(manifest, digest['a01_manifest_sha256']))
        valid = np.load(valid_path)
        assert valid.all()
    else:
        scope = SCOPES[dataset][0]
        sample = read(R10/'sample_lock.json')
        rr = rows(verified(R10/'data_manifest.jsonl', sample['manifest_sha256']))
        valid = np.load(R10/'common_valid.npy')
        assert valid.all()
        valid &= np.load(verified(R10/'scope_masks'/f'{scope}.npy', sample['scope_mask_sha256'][scope]))
        folder = R10/'features'/det
    meta = read(folder/'completion.json')
    if dataset == 'genimage':
        assert meta['model_unchanged'] and meta['valid']==meta['N']==len(rr)
    h = np.load(verified(folder/'features.npy', meta['features_sha256']), mmap_mode='r')
    assert h.shape == (len(rr),14,CFG['detectors'][det])
    return rr, valid, h


def infer(det, dataset, catalog, h, good):
    dim = CFG['detectors'][det]
    qualities, slots = input_layout(VARIANT, CFG['qualities'], CFG['relative_low_qualities'])
    hashes = {item['hashes']['scaler.joblib'] for item in catalog}
    assert len(hashes)==1
    scaler = joblib.load(verified(Path(catalog[0]['task'])/'scaler.joblib', hashes.pop()))
    models = {}
    for item in catalog:
        net = Model(dim, VARIANT, qualities)
        path = verified(Path(item['task'])/'best_bacc.pt', item['hashes']['best_bacc.pt'])
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
        models[item['seed']] = net.to('cuda:0').eval()

    if dataset == 'a01' and det not in R11_DETECTORS:
        batches = np.array_split(good, (len(good)+511)//512)
    else:
        # Preserve R14's GenImage batch boundaries while omitting the excluded samples from metrics.
        full = np.arange(len(h)) if dataset == 'genimage' else good
        batches = [full[i:i+512] for i in range(0,len(full),512)]
    scores = {seed: np.empty(len(h), dtype=np.float32) for seed in models}
    with torch.inference_mode():
        for i, selection in enumerate(batches):
            data = np.asarray(h[np.ix_(selection, slots)])
            transformed = scaler.transform(data.reshape(-1,dim)).reshape(data.shape).astype('float32')
            batch = torch.from_numpy(transformed).to('cuda:0')
            for seed, model in models.items():
                values = model(batch)[0].cpu().numpy()
                if i == 0:
                    assert np.allclose(values, model(batch)[0].cpu().numpy(), rtol=2e-5, atol=2e-5)
                scores[seed][selection] = values
            if i % 100 == 0:
                print('FORWARD', dataset, det, int(selection[-1])+1, len(h), flush=True)
    return {seed: score[good] for seed,score in scores.items()}


def validation_score(item, good, y):
    name = 'validation_predictions_bacc.npz'
    with np.load(verified(Path(item['task'])/name, item['hashes'][name])) as saved:
        assert np.array_equal(saved['index'],good) and np.array_equal(saved['label'],y)
        return saved['score']


def checked_metrics(y, score):
    m = metrics(y,score)
    counts = np.bincount(2*y+(score>0),minlength=4)
    assert np.array_equal(counts,[m[k] for k in ('TN','FP','FN','TP')])
    nf,nr = m['fake_n'],m['real_n']
    assert nf*nr > 0
    auc = (rankdata(score)[y==1].sum()-nf*(nf+1)/2)/(nr*nf)
    assert abs(m['AUC']-auc)<2e-12
    m['AP'] = float(average_precision_score(y,score))
    return m


def references(det, dataset, scope, ref_catalog, good, y):
    if dataset == 'dda_validation':
        folder = R13/'evaluation'/det
        name = 'dda_validation_metrics.csv'
        path = verified(folder/name, read(folder/'summary.json')['files'][name])
        ref = pd.read_csv(path).assign(scope=scope, AP=np.nan)
        for seed in CFG['seeds']:
            score = validation_score(ref_catalog[det,seed],good,y)
            ref.loc[(ref.method==VARIANT)&(ref.seed==seed),'AP'] = average_precision_score(y,score)
    else:
        name = 'per_seed_generator_metrics.csv'
        ref = pd.read_csv(verified(R14/name, read(R14/'completion.json')['files'][name]))
        ref = ref[(ref.detector==det)&(ref.dataset==dataset)&(ref.scope==scope)]
    return ref[ref.method.isin(REFS)].copy()


def evaluate(det, dataset, catalog, ref_catalog, digest, out):
    scope, expected_n, generators = SCOPES[dataset]
    rr, valid, h = inputs(det,dataset,digest)
    good = np.flatnonzero(valid)
    y = np.asarray([rr[i]['label'] for i in good])
    masks = {'ALL': np.ones(len(good),bool)}
    if generators:
        gen = np.asarray([rr[i]['generator'] for i in good])
        masks.update({name:gen==name for name in sorted(set(gen))})
    assert len(y)==expected_n and len(masks)==1+generators
    group_count = len(masks)+bool(generators)
    refs = references(det,dataset,scope,ref_catalog,good,y)
    assert (refs.threshold_logit==0).all() and len(refs)==7*group_count
    for r in refs.itertuples():
        if r.group!='MACRO':
            cell = y[masks[r.group]]
            assert (len(cell),int((cell==0).sum()),int((cell==1).sum()))==(r.N,r.real_n,r.fake_n)
        if r.method == VARIANT:
            assert r.epoch==ref_catalog[det,r.seed]['epoch']
    scores = infer(det,dataset,catalog,h,good) if h is not None else {
        item['seed']:validation_score(item,good,y) for item in catalog}
    new_rows = []
    for item in catalog:
        seed = item['seed']
        score = scores[seed]
        assert score.shape == y.shape and np.isfinite(score).all()
        np.save(out/f'{dataset}_refit_seed{seed}_scores.npy',score)
        keys = dict(dataset=dataset,scope=scope,detector=det,method=NEW,seed=seed,
                    epoch=item['epoch'],threshold_logit=0)
        detail = [dict(keys,group=g,**checked_metrics(y[m],score[m])) for g,m in masks.items()]
        if generators:
            macro = {k: float(np.mean([r[k] for r in detail[1:]])) for k in RATES}
            detail.append(dict(keys,group='MACRO',**dict.fromkeys(COUNTS),**macro))
        new_rows.extend(detail)
    keys = ['dataset','scope','detector','method','seed','epoch','group','threshold_logit']
    frame = pd.concat([refs,pd.DataFrame(new_rows)],ignore_index=True)[keys+COUNTS+RATES]
    lookup = frame.set_index(['method','seed','group'],verify_integrity=True)
    pairs = []
    for r in frame[frame.method==NEW].to_dict('records'):
        for ref in REFS:
            base = lookup.loc[(ref,0 if ref==NATIVE else r['seed'],r['group'])]
            pairs.append(dict({k:r[k] for k in keys},reference=ref,reference_epoch=int(base.epoch),
                              **{'delta_'+k:r[k]-base[k] for k in COUNTS+RATES}))
    assert len(frame)==10*group_count and len(pairs)==9*group_count
    frame.to_csv(out/f'{dataset}_metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/f'{dataset}_paired.csv',index=False)
    print('EVALUATED', dataset, det, len(frame), flush=True)


def main():
    lock()
    det = sys.argv[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    freeze = read(ROOT/'development_freeze.json')
    assert freeze['status']=='FROZEN'
    catalog = read(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    catalog = [item for item in catalog if item['detector']==det]
    assert len(catalog)==3
    ref_catalog = reference_catalog()
    digest = read(ROOT/'preflight.json')['receipts'][det]
    out = ROOT/'evaluation'/det
    out.mkdir(parents=True,exist_ok=True)
    for dataset in SCOPES:
        evaluate(det,dataset,catalog,ref_catalog,digest,out)
    hashes = {p.name:sha(p) for p in out.iterdir() if p.suffix in {'.csv','.npy'}}
    dump(out/'summary.json',dict(status='COMPLETE',detector=det,dataset='dda_validation_a01_genimage',
                                 models=3,scope_counts={d:v[1] for d,v in SCOPES.items()},files=hashes))


if __name__ == '__main__':
    main()
