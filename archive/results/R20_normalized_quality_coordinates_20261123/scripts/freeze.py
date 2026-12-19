import pandas as pd

from ablation import settings
from inputs import reference_catalog
from r07_common import CFG, ROOT, dump, lock, sha
from sources import read, verified


def main():
    lock()
    preflight = read(ROOT/'preflight.json')['detectors']
    refs = reference_catalog()
    catalog = [dict(item,scaler=scaler,variant=f'{scaler}_baseline',reference=True)
               for (scaler, _, _),item in refs.items()]
    from pathlib import Path
    upstream = Path(CFG['r17'])
    frozen = read(upstream/'development_freeze.json')
    prior = read(verified(upstream/'model_catalog.json',frozen['catalog_sha256']))
    catalog.extend(dict(item,reference=True) for item in prior
                   if item['variant'] in [f'{s}_quality_gaps' for s in CFG['scalers']])
    reference_count = len(catalog)
    assert reference_count == 60
    for detector in CFG['detectors']:
        for variant in CFG['variants']:
            scaler, name, _ = settings(variant)
            for seed in CFG['seeds']:
                task = ROOT/'tasks'/detector/f'{variant}_seed{seed}'
                result = read(task/'result.json')
                hist = pd.read_csv(task/'history.csv')
                numerator = hist.validation_TN*hist.validation_fake_n+hist.validation_TP*hist.validation_real_n
                selected = hist.assign(numerator=numerator).sort_values(
                    ['numerator','validation_BCE','epoch'],ascending=[False,True,True]).iloc[0]
                epoch = int(selected.epoch)
                assert result['status']=='COMPLETE' and result['epochs_executed']==len(hist)
                assert result['optimizer_steps']==782*len(hist) and result['selections']['bacc']['epoch']==epoch
                assert (result['train_images'],result['validation_images'],result['calibration_images_used'])==(50000,5000,0)
                assert result['manifest_sha256']==preflight[detector]['datasets']['dda_validation']['manifest_sha256']
                assert result['supcon_active'] and not result['relative_active'] and not result['vae_branch']
                files = ['best_bacc.pt','scaler.joblib','result.json','history.csv','validation_predictions_bacc.npz']
                if name.startswith('alpha'):
                    files.append('validation_predictions_jpeg_muted.npz')
                hashes = {name:sha(task/name) for name in files}
                assert hashes['best_bacc.pt']==result['selections']['bacc']['model_sha256']
                assert hashes['scaler.joblib']==preflight[detector]['scalers'][scaler]['sha256']
                catalog.append(dict(detector=detector,seed=seed,scaler=scaler,variant=variant,epoch=epoch,
                                    task=str(task),hashes=hashes,reference=False))
    dump(ROOT/'model_catalog.json',catalog)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN',trained_tasks=len(catalog)-reference_count,
                                             references=reference_count,catalog_sha256=sha(ROOT/'model_catalog.json')))


if __name__=='__main__':
    main()
