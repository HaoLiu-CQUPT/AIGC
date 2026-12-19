from pathlib import Path
from itertools import zip_longest
import json

import numpy as np
import torch

from r07_common import CFG, ROOT, dump, lock, rows, sha
from r07_model import Model, input_layout, supcon
from sources import development, external, previous_models, evaluation_manifest_digest, read, verified


def check_pair(a, b, keys, total):
    with a.open(encoding='utf8') as fa, b.open(encoding='utf8') as fb:
        n = 0
        for ra, rb in zip_longest(fa, fb):
            x, y = json.loads(ra), json.loads(rb)
            assert all(x[k] == y[k] for k in keys)
            n += 1
    assert n == total


def main():
    lock()
    torch.set_num_threads(2)
    r08, r09 = map(Path, (CFG['r08'], CFG['r09']))
    a01 = Path(CFG['r09_a01'])
    r07, r07_a01 = map(Path, (CFG['r07'], CFG['r07_a01']))
    check_pair(r07/'data_manifest.jsonl', r09/'data_manifest.jsonl',
               ['id', 'label', 'role', 'content_group', 'file_sha256'], 55000)
    check_pair(r07_a01/'data_manifest.jsonl', a01/'data_manifest.jsonl',
               ['id', 'label', 'generator', 'source_index', 'file_sha256'], 152581)
    check_pair(r08/'data_manifest.jsonl', r09/'data_manifest.jsonl',
               ['id', 'label', 'role', 'content_group', 'file_sha256'], 55000)
    check_pair(r08/'external_manifest.jsonl', a01/'data_manifest.jsonl',
               ['id', 'label', 'generator', 'source_index', 'file_sha256'], 152581)
    for det, dim in CFG['detectors'].items():
        dev, folder = development(det)
        config = read(dev/'config.json')
        for k in ('qualities', 'seeds', 'max_epochs', 'patience', 'selection',
                  'batch_size', 'learning_rate', 'weight_decay', 'contrast_weight_max_each',
                  'contrast_ramp_epochs', 'relative_margin', 'supcon_temperature'):
            assert config[k] == CFG[k], k
        dev_lock = read(dev/'sample_lock.json')
        verified(dev/'data_manifest.jsonl', dev_lock['manifest_sha256'])
        dev_mask = np.load(dev/'common_valid.npy')
        assert dev_mask.shape == (55000,) and dev_mask.all()
        assert sum(r['role']=='validation' for r in rows(dev/'data_manifest.jsonl')) == 5000
        manifest, valid, ext_folder, _ = external(det)
        verified(manifest, evaluation_manifest_digest(det))
        ext_mask = np.load(valid)
        assert ext_mask.shape == (152581,) and ext_mask.all()
        assert np.load(ext_folder/'features.npy', mmap_mode='r').shape == (152581, 14, dim)
        models = previous_models(det)
        assert len(models) == 15
        scalers = set()
        for item in models.values():
            task = Path(item['task'])
            for filename in ('scaler.joblib','best_bacc.pt','result.json'):
                file = verified(task/filename,item['hashes'][filename])
                if filename == 'scaler.joblib':
                    scalers.add(sha(file))
        seed = CFG['seeds'][0]
        assert scalers == {sha(dev/'tasks'/det/f'tcn12_bce_seed{seed}'/'scaler.joblib')}
        features = np.load(folder/'features.npy', mmap_mode='r')
        assert features.shape == (55000, 14, dim)
        assert sha(folder/'features.npy') == read(folder/'completion.json')['features_sha256']
        h = torch.from_numpy(features[:8].copy())
        for variant in CFG['variants']:
            q, slots = input_layout(variant, CFG['qualities'], CFG['relative_low_qualities'])
            model = Model(dim, variant, q)
            score, rep, z = model(h[:, slots])
            assert torch.isfinite(score).all()
            expected = list(range(75 if variant.startswith('tcn8_') else 95,39,-5))
            assert q == expected and slots == [0,*(1+CFG['qualities'].index(j) for j in expected)]
            assert not hasattr(model,'E_R') and z.shape[1] == 1+len(expected)
            assert (rep[:,16:] == 0).all()
            aux = supcon(rep,torch.arange(8)%2,CFG['supcon_temperature'])
            assert torch.isfinite(aux)
            assert torch.allclose(aux,supcon(rep[:,:16],torch.arange(8)%2,CFG['supcon_temperature']))
    dump(ROOT/'preflight.json', dict(status='PASSED', development_samples=55000,
                                    external_samples=152581, same_order_and_labels=True,
                                    reused_checkpoints=75, eight_quality_input_verified=True,
                                    no_vae_input_verified=True, supcon_relation_verified=True))



if __name__ == '__main__':
    main()
