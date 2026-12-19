"""Lock the exact frozen add-on checkpoints used by R14 and the R10 R05 references."""
import csv
from pathlib import Path

from r07_common import CFG, ROOT, dump, lock
from r14_evaluate import DETECTORS, METHODS, OLD, R10, R11, R12, R13, frozen_models, read, verify


def main():
    lock()
    checked = read(R10/'model_freeze.json')
    prior = read(verify(R10/'selected_checkpoint_catalog.json', checked['catalog_sha256']))
    items = []
    for det in DETECTORS:
        frozen = frozen_models(det)
        assert {seed for _, seed in frozen} == set(CFG['seeds'])
        for (method, seed), item in frozen.items():
            task, digests = Path(item['task']), item['hashes']
            for name, digest in digests.items():
                verify(task/name, digest)
            items.append(dict(detector=det, method=method, seed=seed, epoch=item['epoch'],
                              checkpoint=str(task/'best_bacc.pt'), model_sha256=digests['best_bacc.pt'],
                              scaler=str(task/'scaler.joblib'), scaler_sha256=digests['scaler.joblib'],
                              training_result=str(task/'result.json'), training_result_sha256=digests['result.json'],
                              history=str(task/'history.csv'), history_sha256=digests['history.csv'],
                              legacy_state_dict=False))
        for item in prior:
            if item['detector'] != det:
                continue
            if item['method'] == 'tcn12_bce':
                assert item['model_sha256'] == frozen['tcn12_bce', item['seed']]['hashes']['best_bacc.pt']
            if item['method'] != 'R05_frozen_old_framework':
                continue
            for path, digest in [('checkpoint', 'model_sha256'), ('scaler', 'scaler_sha256'),
                                 ('training_result', 'training_result_sha256')]:
                verify(Path(item[path]), item[digest])
            items.append(dict(item, method=OLD))
    assert len(items) == 165 and len({(i['detector'],i['method'],i['seed']) for i in items}) == 165
    assert set(i['method'] for i in items) == set(METHODS)-{'native_full'}
    dump(ROOT/'selected_checkpoint_catalog.json', items)
    from r07_common import sha
    dump(ROOT/'model_freeze.json', dict(status='FROZEN', catalog_sha256=sha(ROOT/'selected_checkpoint_catalog.json')))
    details = {}
    for folder in (R11, R12, R13):
        with (folder/'training_details.csv').open(encoding='utf8',newline='') as stream:
            for row in csv.DictReader(stream):
                details[row['detector'], row['variant'], int(row['seed'])] = row
    matched = []
    for item in items:
        if item['method'] == OLD:
            continue
        key = item['detector'], item['method'], item['seed']
        row = details[key]
        assert int(row['selected_epoch']) == item['epoch']
        matched.append(row)
    fields = sorted(set().union(*(r.keys() for r in matched)))
    with (ROOT/'reused_training_details.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(matched)


if __name__ == '__main__':
    main()