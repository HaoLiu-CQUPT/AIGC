from pathlib import Path

import numpy as np

from r07_common import CFG, ROOT, dump, lock, rows, sha
from r07_model import input_layout
from sources import development, external, evaluation_manifest_digest, read, verified

R13 = Path(CFG['r13'])
R14 = Path(CFG['r14'])
R10 = Path(CFG['r10'])
VARIANT = 'tcn8_no_vae_supcon'


def reference_catalog():
    freeze = read(R13/'development_freeze.json')
    return {(r['detector'],r['seed']):r for r in read(verified(R13/'model_catalog.json',freeze['catalog_sha256']))
            if r['method']==VARIANT}


def main():
    lock()
    old = read(R13/'config.json')
    keys = ('detectors','qualities','relative_low_qualities','seeds','max_epochs','patience',
            'selection','early_stopping','optimizer','batch_size','learning_rate','weight_decay',
            'scheduler','contrast_weight_max_each','contrast_ramp_epochs','supcon_temperature',
            'calibration_used','train_target','validation_target','jpeg')
    assert all(CFG[k] == old[k] for k in keys)
    for file in ('r07_model.py','r07_legacy.py','r07_metrics.py','sources.py'):
        assert sha(ROOT/'scripts'/file) == sha(R13/'scripts'/file)
    assert CFG['variants'] == [VARIANT]
    assert input_layout(VARIANT, CFG['qualities'], CFG['relative_low_qualities']) == (list(range(75,39,-5)),[0,*range(5,13)])
    gen = read(R10/'sample_lock.json')
    verified(R10/'data_manifest.jsonl',gen['manifest_sha256'])
    mask = np.load(verified(R10/'scope_masks/dda_development_disjoint.npy',gen['scope_mask_sha256']['dda_development_disjoint']))
    assert mask.shape == (100000,) and int(mask.sum()) == 99991
    verified(R14/'per_seed_generator_metrics.csv',read(R14/'completion.json')['files']['per_seed_generator_metrics.csv'])
    refs = reference_catalog()
    assert len(refs) == 15
    receipts = {}
    for det,dim in CFG['detectors'].items():
        base, folder = development(det)
        manifest = base/'data_manifest.jsonl'
        manifest_hash = sha(manifest)
        dev = rows(manifest)
        assert len(dev)==55000 and np.load(base/'common_valid.npy').all()
        train = [r for r in dev if r['role']=='train']
        val = [r for r in dev if r['role']=='validation']
        tg, vg = ({r['content_group'] for r in split} for split in (train,val))
        assert (len(train),len(val),len(tg),len(vg))==(50000,5000,24996,2500) and not tg.intersection(vg)
        assert sum(r['label'] for r in train)==25000 and sum(r['label'] for r in val)==2500
        assert np.load(folder/'features.npy',mmap_mode='r').shape == (55000,14,dim)
        feature_hash = read(folder/'completion.json')['features_sha256']
        old_scalers = set()
        for seed in CFG['seeds']:
            item = refs[det,seed]
            task = Path(item['task'])
            original = read(verified(task/'result.json',item['hashes']['result.json']))
            assert original['manifest_sha256']==manifest_hash and original['features_sha256']==feature_hash
            for f in ('best_bacc.pt','scaler.joblib','validation_predictions_bacc.npz','history.csv'):
                verified(task/f,item['hashes'][f])
            old_scalers.add(original['scaler_sha256'])
        assert len(old_scalers)==1
        ext, valid, a01_folder, _ = external(det)
        ext_hash = evaluation_manifest_digest(det)
        verified(ext,ext_hash)
        valid_a01 = np.load(valid)
        assert valid_a01.shape == (152581,) and valid_a01.all()
        assert np.load(a01_folder/'features.npy',mmap_mode='r').shape == (152581,14,dim)
        assert np.load(R10/'features'/det/'features.npy',mmap_mode='r').shape == (100000,14,dim)
        receipts[det] = dict(train_manifest_sha256=manifest_hash, train_features_sha256=feature_hash,
                             history_scaler_sha256=old_scalers.pop(), a01_manifest_sha256=ext_hash)
        print('PREFLIGHT', det, flush=True)
    dump(ROOT/'preflight.json',dict(status='PASSED',development=55000,a01=152581,genimage=99991,
                                   references=15,receipts=receipts))


if __name__ == '__main__':
    main()
