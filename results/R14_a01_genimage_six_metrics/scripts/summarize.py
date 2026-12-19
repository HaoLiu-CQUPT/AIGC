"""Summarize checked, paired results by generator and across seeds on the server."""
import pandas as pd

from evaluate import COUNTS, DETECTORS, METHODS, METRICS, ROOT, read, sha, verify, write_json


def main():
    frames = []
    differences = []
    receipts = {}
    for dataset in ('a01', 'genimage'):
        for det in DETECTORS:
            folder = ROOT / 'evaluation' / det
            receipt = read(folder / f'{dataset}_summary.json')
            assert receipt['status'] == 'COMPLETE'
            receipts[f'{dataset}/{det}'] = receipt
            for name, target in [(f'{dataset}_metrics.csv', frames), (f'{dataset}_paired.csv', differences)]:
                target.append(pd.read_csv(verify(folder / name, receipt['files'][name])))
    values = pd.concat(frames, ignore_index=True)
    paired = pd.concat(differences, ignore_index=True)
    assert len(values) == 5 * 35 * (19 + 3*10)
    assert len(paired) == 5 * 63 * (19 + 3*10)
    index = ['dataset', 'scope', 'detector', 'method', 'group']
    metric_summary = values.groupby(index, sort=False)[list(METRICS)].mean().reset_index()
    sd = values.groupby(index, sort=False)[list(METRICS)].std().add_suffix('_seed_sd').reset_index()
    metric_summary = metric_summary.merge(sd, on=index, validate='one_to_one')
    metrics = list(METRICS) + list(COUNTS)
    paired_summary = paired.groupby(index + ['reference'], sort=False)[[f'delta_{k}' for k in metrics]].mean().reset_index()
    summary = metric_summary[(metric_summary.group == 'MACRO') & metric_summary.method.isin(METHODS)].copy()
    assert len(summary) == 4 * len(DETECTORS) * len(METHODS)
    summary['label'] = summary.method.map(METHODS)
    summary['display_detector'] = summary.detector.map(DETECTORS)
    order = {name: i for i, name in enumerate(METHODS)}
    summary = summary.sort_values('method', key=lambda method: method.map(order), kind='stable')
    products = {
        'presentation_data.csv': summary,
        'per_seed_generator_metrics.csv': values,
        'generator_and_all_seed_summary.csv': metric_summary,
        'paired_differences.csv': paired,
        'paired_difference_seed_means.csv': paired_summary,
    }
    for name, frame in products.items():
        frame.to_csv(ROOT / name, index=False)
    write_json(ROOT / 'completion.json', dict(status='COMPLETE', metric_rows=len(values),
               paired_rows=len(paired), new_genimage_frozen_model_evaluations=135,
               test_training=False, test_model_selection=False, test_calibration=False,
               task_receipts=receipts, files={name: sha(ROOT / name) for name in products}))
    print('COMPLETE', len(values), len(paired))


if __name__ == '__main__':
    main()
