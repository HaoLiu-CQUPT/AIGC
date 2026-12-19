import pandas as pd

from evaluate import RATES
from inputs import DATASETS
from r07_common import CFG, ROOT, dump, lock, sha
from sources import read, verified


def main():
    lock()
    metrics, pairs, alpha = [], [], []
    scope = {}
    for detector in CFG['detectors']:
        folder = ROOT/'evaluation'/detector
        summary = read(folder/'summary.json')
        scope[detector] = summary['scope_counts']
        for dataset in DATASETS:
            for destination, suffix in ((metrics,'metrics'),(pairs,'paired'),(alpha,'alpha_muted')):
                name = f'{dataset}_{suffix}.csv'
                destination.append(pd.read_csv(verified(folder/name,summary['files'][name])))
    detail = pd.concat(metrics,ignore_index=True)
    difference = pd.concat(pairs,ignore_index=True)
    muted = pd.concat(alpha,ignore_index=True)
    deltas = ['delta_'+metric for metric in RATES]
    keys = ['detector','dataset','scaler','variant','scope','group']
    catalog = read(ROOT/'model_catalog.json')
    training = []
    for item in catalog:
        from pathlib import Path
        task = Path(item['task'])
        result = read(verified(task/'result.json',item['hashes']['result.json']))
        selected = result.pop('selections')['bacc']
        training.append(dict(result,variant=item['variant'],scaler=item['scaler'],reference=item['reference'],
                             selected_epoch=selected['epoch'],selected_alpha=selected.get('alpha'),
                             adjacent_quality_embedding_l2=selected.get('adjacent_embedding_l2')))
    names = {
        'per_seed_generator_metrics.csv':detail,
        'per_seed_paired_differences.csv':difference,
        'per_seed_alpha_muted.csv':muted,
        'summary_seed_mean.csv':detail.groupby(keys)[RATES].mean().reset_index(),
        'paired_seed_mean.csv':difference.groupby(keys)[deltas].mean().reset_index(),
        'training_details.csv':pd.DataFrame(training),
    }
    for name,frame in names.items():
        frame.to_csv(ROOT/name,index=False)
    dump(ROOT/'completion.json',dict(status='COMPLETE',trained_tasks=sum(not i['reference'] for i in catalog),
                                    reference_models=sum(i['reference'] for i in catalog),scope=scope,
                                    files={name:sha(ROOT/name) for name in names}))


if __name__=='__main__':
    main()
