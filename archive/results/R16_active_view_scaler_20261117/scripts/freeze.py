import pandas as pd

from preflight import VARIANT, reference_catalog
from r07_common import CFG, ROOT, dump, lock, sha
from sources import read, verified


def main():
    lock()
    inputs = read(ROOT/'preflight.json')['receipts']
    original = reference_catalog()
    catalog = []
    for det in CFG['detectors']:
        scaler = read(ROOT/'scalers'/f'{det}.json')
        assert scaler['fit_images']==50000 and scaler['fit_vectors']==450000
        assert scaler['historical_scaler_sha256']==inputs[det]['history_scaler_sha256']
        assert scaler['scaler_sha256']!=scaler['historical_scaler_sha256']
        for seed in CFG['seeds']:
            task = ROOT/'tasks'/det/f'{VARIANT}_seed{seed}'
            result = read(task/'result.json')
            assert result['status']=='COMPLETE'
            assert (result['train_images'],result['validation_images'],result['calibration_images_used'])==(50000,5000,0)
            assert result['scaler_sha256']==scaler['scaler_sha256']
            assert result['manifest_sha256']==inputs[det]['train_manifest_sha256']
            assert result['features_sha256']==inputs[det]['train_features_sha256']
            assert result['supcon_active'] and not result['relative_active'] and not result['vae_branch']
            hist = pd.read_csv(task/'history.csv')
            numerator = hist.validation_TN*hist.validation_fake_n+hist.validation_TP*hist.validation_real_n
            selected = hist.assign(numerator=numerator).sort_values(
                ['numerator','validation_BCE','epoch'],ascending=[False,True,True]).iloc[0]
            epoch = result['selections']['bacc']['epoch']
            assert len(hist)==result['epochs_executed'] and int(selected.epoch)==epoch
            assert result['optimizer_steps']==782*len(hist)
            files = ('best_bacc.pt','scaler.joblib','result.json','history.csv','validation_predictions_bacc.npz')
            hashes = {f:sha(task/f) for f in files}
            assert hashes['best_bacc.pt']==result['selections']['bacc']['model_sha256']
            verified(task/'scaler.joblib',scaler['scaler_sha256'])
            catalog.append(dict(detector=det,seed=seed,epoch=epoch,task=str(task),hashes=hashes,
                                reference_epoch=original[det,seed]['epoch']))
    assert len(catalog)==15
    dump(ROOT/'model_catalog.json',catalog)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN',trained_tasks=len(catalog),
                                             catalog_sha256=sha(ROOT/'model_catalog.json')))


if __name__ == '__main__':
    main()
