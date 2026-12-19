from pathlib import Path
import shutil

import numpy as np
import torch

from ablation import AblationModel
from inputs import DATASETS, R10, reference_catalog, source
from r07_common import CFG, ROOT, dump, lock, rows, sha
from r07_model import Model
from sources import evaluation_manifest_digest, read, verified
import pandas as pd


def check_models():
    qualities = CFG['relative_low_qualities']
    for dim in set(CFG['detectors'].values()):
        torch.manual_seed(34)
        original = Model(dim, CFG['baseline'], qualities)
        features = torch.randn(3,9,dim)
        torch.manual_seed(34)
        unchanged = AblationModel(dim, 'r13_baseline', qualities)
        assert set(original.state_dict()) == set(unchanged.state_dict())
        assert torch.equal(original(features)[0], unchanged(features)[0])
        for variant in CFG['variants']:
            torch.manual_seed(34)
            model = AblationModel(dim, variant, qualities)
            scores, rep, _ = model(features)
            scores.sum().backward()
            assert scores.shape == (3,) and rep.shape == (3,32)
            assert torch.isfinite(scores).all()
            for name in ('P','E_J','fusion_mlp'):
                assert torch.equal(getattr(original,name)[0].weight, getattr(model,name)[0].weight)
            if model.alpha is not None:
                assert model.alpha.grad is not None and torch.isfinite(model.alpha.grad)
            assert torch.all(model.quality_positions[:,1:] > model.quality_positions[:,:-1])


def main():
    lock()
    torch.set_num_threads(2)
    check_models()
    references = reference_catalog()
    results = {}
    gen_lock = read(R10/'sample_lock.json')
    estimated_bytes = 0
    for detector, dim in CFG['detectors'].items():
        datasets = {}
        for dataset in DATASETS:
            manifest, valid_path, folder = source(detector,dataset)
            digest = sha(manifest)
            valid = np.load(valid_path)
            size = dict(dda_validation=55000,a01=152581,genimage=100000)[dataset]
            assert valid.shape == (size,) and valid.all()
            estimated_bytes += size*8*dim*4
            if dataset == 'a01':
                assert digest == evaluation_manifest_digest(detector)
            elif dataset == 'genimage':
                assert digest == gen_lock['manifest_sha256']
            else:
                rr = rows(manifest)
                train = [r for r in rr if r['role']=='train']
                val = [r for r in rr if r['role']=='validation']
                tg = {r['content_group'] for r in train}
                vg = {r['content_group'] for r in val}
                assert (len(train),len(val),len(tg),len(vg))==(50000,5000,24996,2500)
                assert tg.isdisjoint(vg) and sum(r['label'] for r in train)==25000 and sum(r['label'] for r in val)==2500
            features = folder/'features.npy'
            meta = read(folder/'completion.json')
            assert np.load(features,mmap_mode='r').shape == (size,14,dim)
            if dataset == 'dda_validation':
                verified(features, meta['features_sha256'])
            datasets[dataset] = dict(length=size,manifest_sha256=digest,valid_sha256=sha(valid_path),
                                     features_sha256=meta['features_sha256'])
        scalers = {}
        for scaler in CFG['scalers']:
            for seed in CFG['seeds']:
                ref = references[scaler,detector,seed]
                task = Path(ref['task'])
                for name in ('result.json','best_bacc.pt','scaler.joblib','validation_predictions_bacc.npz'):
                    verified(task/name,ref['hashes'][name])
                result = read(task/'result.json')
                dev = datasets['dda_validation']
                assert result['manifest_sha256']==dev['manifest_sha256']
                assert result['features_sha256']==dev['features_sha256']
                assert result['scaler_sha256']==ref['hashes']['scaler.joblib']
                current = dict(path=str(task/'scaler.joblib'),sha256=result['scaler_sha256'])
                if scaler in scalers:
                    assert scalers[scaler]['sha256']==current['sha256']
                else:
                    scalers[scaler]=current
        assert scalers['r13']['sha256']!=scalers['r16']['sha256']
        results[detector]=dict(datasets=datasets,scalers=scalers)
        print('PREFLIGHT',detector,flush=True)
    upstream = Path(CFG['r17'])
    old_preflight = read(upstream/'preflight.json')
    assert results == old_preflight['detectors'], 'R17 sample/scaler/cache mismatch'
    old_freeze = read(upstream/'development_freeze.json')
    old_catalog = read(verified(upstream/'model_catalog.json',old_freeze['catalog_sha256']))
    weighted = [item for item in old_catalog if item['variant'].endswith('_quality_gaps')]
    assert len(weighted)==30
    for item in weighted:
        for name, digest in item['hashes'].items():
            verified(Path(item['task'])/name,digest)
    for det in CFG['detectors']:
        summary = read(upstream/'evaluation'/det/'summary.json')
        for dataset in DATASETS:
            name = f'{dataset}_scores.npz'
            verified(upstream/'evaluation'/det/name,summary['files'][name])
    side = Path(CFG['r16'])
    info = read(side/'preflight.json')['receipts']
    for det in CFG['detectors']:
        assert info[det]['train_manifest_sha256']==results[det]['datasets']['dda_validation']['manifest_sha256']
        assert info[det]['train_features_sha256']==results[det]['datasets']['dda_validation']['features_sha256']
        assert info[det]['a01_manifest_sha256']==results[det]['datasets']['a01']['manifest_sha256']
    name = 'per_seed_generator_metrics.csv'
    verified(side/name,read(side/'completion.json')['files'][name])
    # Endpoint and interval ratios; identical initial learned weights across variants.
    for dim in set(CFG['detectors'].values()):
        nets=[]
        for v in ('r16_uniform01','r16_weighted01'):
            torch.manual_seed(20261014)
            net=AblationModel(dim,v,CFG['relative_low_qualities'])
            rho=net.quality_positions.flatten()
            expected=torch.tensor(CFG['normalized_positions'][v.split('_',1)[1]])
            assert torch.equal(rho,expected) and rho[0]==0 and rho[-1]==1
            nets.append(net)
        assert all(torch.equal(a,b) for a,b in zip(nets[0].parameters(),nets[1].parameters()))
    free = shutil.disk_usage(ROOT).free
    assert free > 4*1024**3, free
    gap = read(ROOT/'config.json')['quality_gap_multipliers']
    assert len(gap)==7 and min(gap)>=1 and max(gap)>1
    dump(ROOT/'preflight.json',dict(status='PASSED',detectors=results,
                                    references=len(references),additional_residual_cache_bytes=0,
                                    filesystem_free_bytes=free))


if __name__ == '__main__':
    main()
