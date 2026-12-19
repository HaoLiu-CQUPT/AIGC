import shutil

from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from shared import DA, METHOD, R21, REFERENCES, dataset_inputs, development_reference, external_reference, metric_rows, token
from statistics_r21 import COUNTS, RATES

import numpy as np
import pandas as pd


def compare(frame):
    table = frame.set_index(['method', 'seed', 'group'])
    output = []
    for row in frame[frame.method == METHOD].itertuples(index=False):
        for method, seed in REFERENCES:
            if seed not in (0, row.seed):
                continue
            ref = table.loc[method, seed, row.group]
            assert row.N == ref['N']
            fields = {k:getattr(row, k) for k in ('detector', 'dataset', 'scope', 'method', 'seed', 'group')}
            output.append(dict(**fields, reference=method, reference_seed=seed,
                               **{f'delta_{k}':getattr(row, k)-ref[k] for k in (*COUNTS, *RATES)}))
    return pd.DataFrame(output)


def development_scores(detector, entries):
    records, valid, _, _, _ = dataset_inputs(detector, DA)
    indices = np.flatnonzero(valid & np.array([r['role'] == 'validation' for r in records]))
    labels = np.array([records[i]['label'] for i in indices])
    values = development_reference(detector, indices, labels)
    for row in entries:
        path = verified(ROOT/row['task']/'validation.npz', row['files']['validation.npz'])
        with np.load(path) as saved:
            assert np.array_equal(saved['index'], indices) and np.array_equal(saved['label'], labels)
            values[METHOD, row['seed']] = saved['score'].copy()
    return metric_rows(detector, DA, indices, records, values)[1]


def external_scores(dataset, detector, common):
    records, _, _, _, receipt = dataset_inputs(detector, dataset)
    folder = ROOT/'evaluation'/detector/dataset
    info = metadata(folder/'summary.json')
    assert info['manifest_sha256'] == receipt['manifest_sha256']
    name = 'scores_and_choices.npz'
    with np.load(verified(folder/name, info['files'][name])) as saved:
        offsets = np.searchsorted(saved['index'], common)
        labels = np.array([records[i]['label'] for i in common])
        assert np.array_equal(saved['index'][offsets], common) and np.array_equal(saved['label'][offsets], labels)
        values = external_reference(detector, dataset, common, labels)
        for seed in CFG['seeds']:
            key = METHOD, seed
            values[key] = saved['score_'+token(key)][offsets]
    return metric_rows(detector, dataset, common, records, values)[1]


def learning_curves(histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = []
    for detector, history in histories.groupby('detector'):
        fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout='constrained')
        for col, (seed, run) in enumerate(history.groupby('seed')):
            for row, metric in enumerate(('BCE', 'BACC')):
                ax = axes[row, col]
                ax.plot(run.epoch, run[f'train_{metric}'], label='Train')
                ax.plot(run.epoch, run[f'validation_{metric}'], label='DDA validation')
                ax.axvline(run.selected_epoch.iloc[0], color='gray', ls=':', label='Selected epoch')
                ax.set(title=f'{seed} | {metric}', xlabel='Epoch')
                if row == col == 0:
                    ax.legend(frameon=False)
        name = f'learning_curves_{detector}.png'
        fig.savefig(ROOT/name, dpi=130)
        plt.close(fig)
        names.append(name)
    return names


def report(development_only=False):
    freeze = metadata(ROOT/'development_freeze.json')
    entries = metadata(verified(ROOT/'model_catalog.json', freeze['catalog_sha256']))
    all_rows = []
    for detector in CFG['detectors']:
        all_rows.extend(development_scores(detector, [row for row in entries if row['detector'] == detector]))
    coverage = {}
    if not development_only:
        for dataset in CFG['datasets']:
            common = None
            coverage[dataset] = {}
            for detector in CFG['detectors']:
                folder = ROOT/'evaluation'/detector/dataset
                info = metadata(folder/'summary.json')
                with np.load(verified(folder/'scores_and_choices.npz', info['files']['scores_and_choices.npz'])) as saved:
                    indices = saved['index']
                common = indices if common is None else np.intersect1d(common, indices, assume_unique=True)
                coverage[dataset][detector] = dict(locked=info['scope_counts']['locked'], valid=len(indices),
                                                   exclusions=info['exclusions'])
            coverage[dataset]['common'] = len(common)
            for detector in CFG['detectors']:
                all_rows.extend(external_scores(dataset, detector, common))
    frame = pd.DataFrame(all_rows)
    paired = pd.concat([compare(rows) for _, rows in frame.groupby(['detector', 'dataset'], sort=False)], ignore_index=True)
    prefix = 'development_' if development_only else ''
    metrics, deltas = prefix+'per_seed_generator_metrics.csv', prefix+'per_seed_paired_differences.csv'
    frame.to_csv(ROOT/metrics, index=False)
    paired.to_csv(ROOT/deltas, index=False)
    means = frame.groupby(['dataset', 'detector', 'scope', 'group', 'method'], sort=False)[list(RATES)].mean().reset_index()
    mean_name = prefix+'seed_mean_metrics.csv'
    means.to_csv(ROOT/mean_name, index=False)
    mean_deltas = prefix+'seed_mean_paired_differences.csv'
    paired.groupby(['dataset', 'detector', 'scope', 'group', 'method', 'reference'], sort=False)[
        [f'delta_{key}' for key in (*COUNTS, *RATES)]].mean().reset_index().to_csv(ROOT/mean_deltas, index=False)
    label = 'DEVELOPMENT_ZH.md' if development_only else 'REPORT_ZH.md'
    lines = ['# R27 从 J75 按特征距离选八档', '',
             '固定严格 p_fake > 0.5。0 真 1 假。R05 为 R08 在新增鉴伪器上以原流程重训的完整框架。',
             '下表使用外测生成器等权宏平均，DDA 验证用汇总。训练方法取三 seed 均值。逐 seed、逐生成器、宏平均与汇总的完整指标和混淆矩阵见 CSV。', '']
    displayed = ['AUC', 'ACC', 'BACC', 'TNR', 'TPR', 'FPR', 'AP', 'precision', 'F1']
    for (dataset, detector), table in means.groupby(['dataset', 'detector'], sort=False):
        group = 'ALL' if dataset == DA else 'MACRO'
        lines.extend([f'## {dataset} · {detector}', '',
                      '| 方法 | '+' | '.join(displayed)+' |', '|---|'+'---:|'*len(displayed)])
        for _, row in table[table.group == group].iterrows():
            lines.append(f'| {row.method} | '+' | '.join(f'{100*row[key]:.2f}' for key in displayed)+' |')
        lines.append('')
    lines.extend(['DDA 验证只和同一验证样本上的方法比较。外测范围沿用已见 A01 及 GenImage。',
                  '历史 R05 dev_fpr5 另列，仅作为历史操作点回顾。各方法相对原头、R05、R21 固定和先提特征路径的差值见配对表。'])
    (ROOT/label).write_text('\n'.join(lines)+'\n', encoding='utf-8')
    names = [metrics, deltas, mean_name, mean_deltas, label]
    if development_only:
        fields = ('detector', 'variant', 'seed', 'train_images', 'val_images', 'train_content_groups',
                  'val_content_groups', 'calibration_images', 'executed_epochs', 'selected_epoch', 'steps',
                  'early_stopped', 'seconds', 'parameters', 'selector_parameters', 'threshold')
        pd.DataFrame([{key:row[key] for key in fields} for row in entries]).to_csv(ROOT/'training_details.csv', index=False)
        history = pd.concat([pd.read_csv(verified(ROOT/row['task']/'history.csv', row['files']['history.csv'])).assign(
            detector=row['detector'], seed=row['seed'], selected_epoch=row['selected_epoch'])
            for row in entries], ignore_index=True)
        history.to_csv(ROOT/'epoch_metrics.csv', index=False)
        names += ['training_details.csv', 'epoch_metrics.csv', *learning_curves(history)]
        status, marker = 'DEVELOPMENT_COMPLETE', 'development_completion.json'
    else:
        status, marker = 'COMPLETE', 'completion.json'
        names.extend(metadata(ROOT/'development_completion.json')['files'])
    historical = 'historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(R21/historical, metadata(R21/'completion.json')['files'][historical]), ROOT/historical)
    names.append(historical)
    dump(ROOT/marker, dict(status=status, trained_tasks=len(entries), coverage=coverage,
                          files={name:sha(ROOT/name) for name in names}))


if __name__ == '__main__':
    import sys
    lock()
    report('--development' in sys.argv)
