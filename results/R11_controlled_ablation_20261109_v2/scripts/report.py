from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import COUNTS, OLD, verified
from preflight import read
from r07_common import CFG, ROOT, SOURCE, dump, lock, sha
from r07_metrics import MEASURES


def table(frame, keys, measures, signed=False):
    headers = keys + measures
    lines = ['|' + '|'.join(headers) + '|', '|' + '|'.join(['---'] * len(headers)) + '|']
    style = '+.2f' if signed else '.2f'
    for _, r in frame.iterrows():
        values = [str(r[k]) for k in keys]
        values += [format(100*r[k], style) if np.isfinite(r[k]) else '—' for k in measures]
        lines.append('|' + '|'.join(values) + '|')
    return '\n'.join(lines)


def main():
    lock()
    metrics, differences = [], []
    for dataset in ['dda_validation', 'a01', 'genimage']:
        for detector in CFG['detectors']:
            folder = ROOT/'evaluation'/dataset/detector
            summary = read(folder/'summary.json')
            assert summary['models'] == 36 and summary['status'] == 'COMPLETE'
            for name, digest in summary['scores'].items():
                verified(folder/name, digest)
            metrics.append(pd.read_csv(verified(folder/'metrics.csv', summary['metrics_sha256'])))
            differences.append(pd.read_csv(verified(folder/'paired_differences.csv', summary['differences_sha256'])))
    metrics = pd.concat(metrics, ignore_index=True)
    delta = pd.concat(differences, ignore_index=True)
    keys = ['dataset', 'scope', 'detector', 'method', 'group']
    delta_cols = ['delta_'+k for k in MEASURES]
    assert not metrics.duplicated(keys+['seed']).any()
    assert not delta.duplicated(keys+['seed', 'reference']).any()
    counted = metrics.dropna(subset=['N'])
    assert (counted[['TN', 'FP', 'FN', 'TP']].sum(axis=1) == counted['N']).all()
    assert np.allclose(metrics['BACC'], (metrics['TPR']+metrics['TNR'])/2, equal_nan=True)
    metrics.to_csv(ROOT/'per_seed_generator_metrics.csv', index=False)
    delta.to_csv(ROOT/'paired_differences.csv', index=False)
    mean = metrics.groupby(keys)[MEASURES].mean().reset_index()
    metrics.groupby(keys)[MEASURES].agg(['mean', 'std']).to_csv(ROOT/'seed_summary.csv')
    dm = delta.groupby(keys+['reference'])[delta_cols].mean().reset_index()
    dm.to_csv(ROOT/'difference_summary.csv', index=False)
    means = mean[mean.group.isin(['MACRO', 'ALL'])]
    means.to_csv(ROOT/'macro_all_summary.csv', index=False)
    metrics[(metrics.group=='ALL') & metrics.seed.isin([0, CFG['seeds'][0]])].to_csv(
        ROOT/'primary_seed_ALL_confusion.csv', index=False)

    historical = pd.read_csv(SOURCE/'summary_metrics.csv', dtype={'size': str})
    h = historical[(historical.detector.isin(CFG['detectors'])) & (historical.group=='MACRO')
                   & (historical.operating_point=='dev_fpr5')
                   & (historical.method.isin(['original_head_full', 'original_head_x', 'original_head_aligned'])
                      | ((historical.method=='full_response') & (historical['size']=='50000')))]
    assert len(h) >= 4
    h.to_csv(ROOT/'historical_r05_dev_fpr5.csv', index=False)

    freeze = read(ROOT/'development_freeze.json')
    catalog = read(verified(ROOT/'model_catalog.json', freeze['catalog_sha256']))
    details = []
    for item in catalog:
        task = Path(item['task'])
        r = read(verified(task/'result.json', item['hashes']['result.json']))
        history = pd.read_csv(verified(task/'history.csv', item['hashes']['history.csv']))
        assert len(history) == r['epochs_executed']
        selected = history[history.epoch==item['epoch']].iloc[0]
        details.append({k: v for k, v in r.items() if k != 'selections'} |
                       dict(reused=item['reused'], selected_epoch=item['epoch'],
                            selected_train_BACC=selected.train_BACC, selected_validation_BACC=selected.validation_BACC,
                            selected_train_BCE=selected.train_BCE, selected_validation_BCE=selected.validation_BCE,
                            history=str(task/'history.csv')))
    pd.DataFrame(details).to_csv(ROOT/'training_details.csv', index=False)

    for det in CFG['detectors']:
        fig, axes = plt.subplots(2, 2, figsize=(16, 9))
        for item in catalog:
            if item['detector'] != det or item['seed'] != CFG['seeds'][0]:
                continue
            hist = pd.read_csv(Path(item['task'])/'history.csv')
            for ax, name in zip(axes.flat, ['train_BCE', 'validation_BCE', 'train_BACC', 'validation_BACC']):
                ax.plot(hist.epoch, hist[name], label=item['method'])
                ax.set(title=name, xlabel='epoch')
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(ROOT/f'learning_curves_{det}.png', dpi=150)
        plt.close(fig)

    views = [('dda_validation', 'dda_validation', 'ALL'), ('a01', 'historical_common', 'MACRO'),
             ('genimage', 'official_full', 'MACRO'), ('genimage', 'dda_development_disjoint', 'MACRO'),
             ('genimage', 'a01_exact_unseen_diagnostic', 'ALL')]
    lines = ['# R11 受控消融结果',
             '开发与外测已完成。UnivFD、RINE-4class 各 3 seed，36 个新增任务和 36 个 R07 复用任务。',
             '0 真、1 假，严格 fake logit>0 等价于概率>0.5。DDA 验证 5,000 张用于选权重。A01 152,581 张，历史排除 17 张。GenImage 三范围 100,000 / 99,991 / 11,796 张，最后一项仅 BigGAN 双类别有效。所有方法同一范围共用样本，新增排除 0。两套外测均曾评测。',
             '表内指标为百分比，差值为百分点。每个 seed 分开算后取均值。逐生成器、MACRO、ALL、各 seed 的整数混淆矩阵和相对原图原头及 R05 的完整差值见 CSV。']
    for dataset, scope, group in views:
        subset = means[(means.dataset==dataset) & (means.scope==scope) & (means.group==group)]
        lines += [f'## {dataset} / {scope} / {group}', table(subset, ['detector', 'method'], MEASURES)]
        edges = dm[(dm.dataset==dataset)&(dm.scope==scope)&(dm.group==group)]
        edges = edges[[r in CFG['paired_controls'].get(m, []) for m, r in zip(edges.method, edges.reference)]]
        lines.append(table(edges, ['detector', 'method', 'reference'], delta_cols))
    lines += ['## R05 历史 dev_fpr5',
              '以下为历史 DDA 开发校准操作点，外测实际 FPR 可超过 5%。本轮固定 0.5 的差值使用同操作点的 R05。',
              table(h, ['detector', 'method'], MEASURES),
              '训练的公式、配置与变量定义见 protocol.md。实际训练组数、选中与执行 epoch、优化步数和耗时见 training_details.csv，逐 epoch 指标、损失和训练验证差距见任务历史及学习曲线。',
              '去 VAE 变体的训练与推理输入无逐图重建，固定 scaler 的历史拟合含 R21。八档组的 TCN 和启用时的 Lrel 均只使用 J75–J40。']
    (ROOT/'REPORT_ZH.md').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')
    dump(ROOT/'completion.json', dict(status='COMPLETE', reused=36, newly_trained=36,
                                      metrics_rows=len(metrics), paired_difference_rows=len(delta),
                                      test_selection=False, report_sha256=sha(ROOT/'REPORT_ZH.md')))


if __name__ == '__main__':
    main()
