from pathlib import Path
from preflight import read
from r07_common import CFG, ROOT, dump, lock, sha


def main():
    lock()
    dev = Path(CFG['development'])
    old = read(dev/'development_freeze.json')['files']
    catalog = []
    for detector in CFG['detectors']:
        for variant in CFG['reused_variants'] + CFG['variants']:
            reused = variant in CFG['reused_variants']
            for seed in CFG['seeds']:
                source = dev if reused else ROOT
                task = source/'tasks'/detector/f'{variant}_seed{seed}'
                result = read(task/'result.json')
                assert result['status'] == 'COMPLETE'
                assert (result['detector'], result['variant'], result['seed']) == (detector, variant, seed)
                assert (result['train_images'], result['validation_images']) == (50000, 5000)
                assert result['calibration_images_used'] == 0
                hashes = {name: sha(task/name) for name in (
                    'best_bacc.pt', 'scaler.joblib', 'result.json', 'history.csv', 'validation_predictions_bacc.npz')}
                assert hashes['best_bacc.pt'] == result['selections']['bacc']['model_sha256']
                assert hashes['scaler.joblib'] == result['scaler_sha256']
                if reused:
                    for name in ('best_bacc.pt', 'scaler.joblib', 'result.json'):
                        assert hashes[name] == old[(task/name).relative_to(dev).as_posix()]
                catalog.append(dict(detector=detector, method=variant, seed=seed, reused=reused,
                                    epoch=result['selections']['bacc']['epoch'], task=str(task), hashes=hashes))
    dump(ROOT/'model_catalog.json', catalog)
    dump(ROOT/'development_freeze.json', dict(status='FROZEN', reused=36, newly_trained=36,
                                             catalog_sha256=sha(ROOT/'model_catalog.json')))


if __name__ == '__main__':
    main()
