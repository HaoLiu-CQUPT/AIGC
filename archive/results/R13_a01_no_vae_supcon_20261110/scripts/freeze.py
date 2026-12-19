import pandas as pd

from r07_common import CFG, ROOT, dump, lock, sha
from pathlib import Path
from sources import development, previous_models, read


def main():
    lock()
    catalog = []
    for det in CFG['detectors']:
        dev, folder = development(det)
        frozen = previous_models(det)
        feature_hash = read(folder/'completion.json')['features_sha256']
        manifest_hash = sha(dev/'data_manifest.jsonl')
        shared_scaler = None
        for variant in CFG['reused_variants'] + CFG['variants']:
            reused = variant in CFG['reused_variants']
            for seed in CFG['seeds']:
                task = (Path(frozen[variant,seed]['task']) if reused else
                        ROOT/'tasks'/det/f'{variant}_seed{seed}')
                r = read(task/'result.json')
                assert r['status']=='COMPLETE' and (r['detector'],r['variant'],r['seed'])==(det,variant,seed)
                assert (r['train_images'],r['validation_images'],r['calibration_images_used'])==(50000,5000,0)
                assert r['features_sha256']==feature_hash and r['manifest_sha256']==manifest_hash
                hashes = {name:sha(task/name) for name in (
                    'best_bacc.pt','scaler.joblib','result.json','history.csv','validation_predictions_bacc.npz')}
                sel = r['selections']['bacc']
                assert hashes['best_bacc.pt']==sel['model_sha256'] and hashes['scaler.joblib']==r['scaler_sha256']
                if reused:
                    for name in ('best_bacc.pt','scaler.joblib','result.json'):
                        assert hashes[name]==frozen[variant,seed]['hashes'][name]
                if not reused:
                    assert not r['vae_branch'] and not r['relative_active']
                    assert r['supcon_active'] == variant.endswith('_supcon')
                    assert r['jpeg_qualities'] == list(range(75 if variant.startswith('tcn8_') else 95,39,-5))
                if shared_scaler is None:
                    shared_scaler = hashes['scaler.joblib']
                assert shared_scaler == hashes['scaler.joblib']
                h = pd.read_csv(task/'history.csv')
                assert len(h)==r['epochs_executed']
                h['numerator'] = h.validation_TN*h.validation_fake_n + h.validation_TP*h.validation_real_n
                top = h.sort_values(['numerator','validation_BCE','epoch'],ascending=[False,True,True]).iloc[0]
                assert int(top.epoch)==sel['epoch']
                catalog.append(dict(detector=det,method=variant,seed=seed,reused=reused,
                                    epoch=sel['epoch'],task=str(task),hashes=hashes))
    dump(ROOT/'model_catalog.json',catalog)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN', reused=75,newly_trained=45,
                                            catalog_sha256=sha(ROOT/'model_catalog.json')))


if __name__ == '__main__':
    main()
