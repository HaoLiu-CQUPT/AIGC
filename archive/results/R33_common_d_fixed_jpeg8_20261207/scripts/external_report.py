"""Aggregate all frozen paired external predictions and draw the six comparisons."""

from argparse import ArgumentParser
import shutil

import numpy as np
import pandas as pd

from r07_common import CFG, ROOT, dump, metadata, sha, utc, verified
from external_sources import (ALIGNED, DATASETS, DISPLAY, EXPECTED, METHOD, NATIVE, OLD, R29, REFS,
                              comparison_inputs, external_lock, frozen, r30_score, score_key, select_rows)
from statistics_r21 import COUNTS, RATES, cells, classify_metrics


LABELS = {NATIVE:'Native original head', ALIGNED:'Aligned original head', OLD:'R05 full framework',
          'fixed':'R21 fixed', 'feature_first':'R21 feature-first', METHOD:'R33 fixed eight'}
PRESENTED = (NATIVE, OLD, 'fixed', 'feature_first', METHOD)
KEYS = ['dataset', 'detector', 'scope', 'group', 'method']
METRICS = [*COUNTS, *RATES]
DELTAS = [f'delta_{key}' for key in METRICS]


def metric_cells(dataset, labels, scores, groups):
    if dataset == 'chameleon':
        return cells(labels, scores)
    if dataset != 'synthbuster':
        return cells(labels, scores, groups)
    results = {'ALL': classify_metrics(labels, scores)}
    names = np.unique(groups[labels == 1])
    assert len(names) == 9
    for name in names:
        mask = (labels == 0) | (groups == name)
        results[name] = classify_metrics(labels[mask], scores[mask])
    results['MACRO'] = dict(**{k:float(np.mean([results[group][k] for group in names])) for k in RATES},
                            **{k:results['ALL'][k] if k in ('N','real_n','fake_n') else None for k in COUNTS})
    return results


def collect(dataset, detector, freeze):
    records, indices, prior, receipt, _, _ = comparison_inputs(dataset, detector)
    base = ROOT/'evaluation'/dataset/detector
    summary = metadata(base/'summary.json')
    assert summary['status'] == 'COMPLETE' and summary['manifest_sha256'] == receipt['manifest_sha256']
    assert summary['development_freeze_sha256'] == sha(ROOT/'development_freeze.json')
    assert summary['qualities'] == freeze['qualities'][detector] and not summary['per_image_quality_selection']
    with np.load(verified(base/'scores.npz', summary['scores_sha256'])) as saved:
        scored = dict(saved)
    assert np.array_equal(scored['index'], np.setdiff1d(indices, [row['index'] for row in summary['failures']]))
    assert np.all(scored['q'] == np.asarray(freeze['qualities'][detector]))
    return records, indices, prior, receipt, summary, scored


def figures(dataset, means, group, count, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.6,5.2), layout='constrained')
    positions = np.arange(len(DISPLAY))
    colors = ['#707e89','#9e8059','#829472','#4f829d','#ba4a39']
    for i,(method,color) in enumerate(zip(PRESENTED, colors)):
        data = means[(means.method == method) & (means.scope == 'paired_main') & (means.group == group)]
        heights = 100*data.set_index('detector').reindex(DISPLAY)['BACC']
        ax.bar(positions+(i-2)*.16, heights, .15, color=color, label=LABELS[method])
    ax.set(xticks=positions, xticklabels=list(DISPLAY.values()),
           ylabel='Balanced accuracy (%)', ylim=(0, 100))
    ax.set_title(f'{DATASETS[dataset]}  |  {count:,} paired images', loc='left', fontweight='bold', pad=28)
    ax.legend(loc='lower left', bbox_to_anchor=(0,1.005), ncol=5, frameon=False, fontsize=8.5)
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    ax.spines[['right','top']].set_visible(False)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def summarize(dataset):
    freeze = metadata(ROOT/'development_freeze.json')
    common = None
    states, manifests = {}, {}
    for detector in DISPLAY:
        records, indices, refs, receipt, summary, scored = collect(dataset, detector, freeze)
        identities = [(records[i]['id'], records[i]['label'], records[i].get('generator'), records[i]['file_sha256'])
                      for i in indices]
        if common is None:
            paired_identity = identities
            scope_ids = indices
            common = indices
        assert paired_identity == identities and np.array_equal(scope_ids, indices), (dataset, detector)
        manifests[detector] = receipt['manifest_sha256']
        common = np.intersect1d(common, scored['index'], assume_unique=True)
        states[detector] = refs, summary, scored
    out = ROOT/'reports'/dataset
    out.mkdir(parents=True, exist_ok=True)
    group = 'ALL' if dataset == 'chameleon' else 'MACRO'
    labels = np.array([records[i]['label'] for i in common], dtype='int64')
    groups = np.array([records[i].get('generator','') for i in common])
    masks = {'paired_main':np.ones(len(common), dtype=bool)}
    if dataset == 'aiginow':
        subsets = np.array([records[i]['subset'] for i in common])
        masks.update({name:subsets==name for name in np.unique(subsets)})
    if dataset == 'genimage':
        source = frozen.R10
        scope = 'a01_exact_unseen_diagnostic'
        pin = metadata(source/'sample_lock.json')['scope_mask_sha256'][scope]
        mask = np.load(verified(source/'scope_masks'/f'{scope}.npy', pin))
        masks[scope] = mask[common]
    table, paired, timing, failures = [], [], {}, []
    ref_positions = np.searchsorted(scope_ids, common)
    for detector, (refs, summary, scored) in states.items():
        positions = select_rows(scored, common, labels)
        values = {key:array[ref_positions] for key,array in refs.items()}
        values.update({(METHOD,seed):scored[score_key(METHOD,seed)][positions] for seed in CFG['seeds']})
        raw = out/f'paired_{detector}.npz'
        r30_score.save_arrays(raw, dict(index=common, label=labels, generator=groups,
                                      q=scored['q'][positions], **{score_key(*k):v for k,v in values.items()}))
        for scope, mask in masks.items():
            all_metrics = {key:metric_cells(dataset, labels[mask], val[mask], groups[mask]) for key,val in values.items()}
            for (method, seed), measures in all_metrics.items():
                for subgroup, metrics in measures.items():
                    row = dict(dataset=dataset, detector=detector, scope=scope, group=subgroup, method=method, seed=seed)
                    table.append(dict(**row, threshold_logit=0, **metrics))
                    if method == METHOD:
                        for reference, ref_seed in REFS:
                            if ref_seed in (0,seed):
                                ref = all_metrics[reference,ref_seed][subgroup]
                                assert ref['N'] == metrics['N']
                                diff = {f'delta_{key}':metrics[key]-ref[key] if metrics[key] is not None else None
                                        for key in METRICS}
                                paired.append(dict(**row, reference=reference, reference_seed=ref_seed, **diff))
        timing[detector] = {key:summary[key] for key in ('seconds','fresh_qualities','cached_qualities','attempted','rows')}
        failures.extend(dict(detector=detector, **error) for error in summary['failures'])
    frame, deltas = pd.DataFrame(table), pd.DataFrame(paired)
    means = frame.groupby(KEYS, as_index=False)[METRICS].mean()
    mean_deltas = deltas.groupby([*KEYS,'reference'], as_index=False)[DELTAS].mean()
    outputs = {'per_seed_group_metrics.csv':frame, 'per_seed_paired_differences.csv':deltas,
               'seed_mean_metrics.csv':means, 'seed_mean_paired_differences.csv':mean_deltas}
    for name, data in outputs.items():
        data.to_csv(out/name, index=False)
    figures(dataset, means, group, len(common), out/'method_comparison.png')
    files = [*outputs,'method_comparison.png',*(f'paired_{d}.npz' for d in DISPLAY)]
    dump(out/'completion.json', dict(status='COMPLETE', dataset=dataset, manifest_sha256_by_detector=manifests,
         historical_paired=EXPECTED[dataset], paired=len(common), true=int((labels==0).sum()),
         fake=int((labels==1).sum()), primary_group=group, runtime=timing, failures=failures,
         scopes={key:int(mask.sum()) for key,mask in masks.items()},
         files={name:sha(out/name) for name in files}))


def training_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    frame = pd.read_csv(ROOT/'epoch_metrics.csv')
    fig, axes = plt.subplots(5,2,figsize=(11,13),layout='constrained')
    for row,(detector,name) in enumerate(DISPLAY.items()):
        selected = frame[frame.detector==detector]
        variants = list(selected.variant.unique())
        for variant,color in zip(variants, ['#236e8e','#ac4e3c']):
            for _,task in selected[selected.variant==variant].groupby('seed'):
                for i,y in enumerate(('BACC','total')):
                    ax=axes[row,i]
                    ax.plot(task.epoch,task[f'validation_{y}'],color=color,alpha=.6,lw=1)
                    ax.plot(task.epoch,task[f'train_{y}'],color=color,alpha=.3,lw=1,ls='--')
        for i,column in enumerate(('BACC','Total loss')):
            axes[row,i].set(title=f'{name}  |  {column}',xlabel='Epoch')
            axes[row,i].grid(axis='y',alpha=.2)
    fig.suptitle('DDA development learning curves · Solid validation · Dashed training · Blue d=0.09 · Red d=0.08')
    fig.savefig(ROOT/'learning_curves.png',dpi=145)
    plt.close(fig)


def finish():
    freeze = metadata(ROOT/'development_freeze.json')
    receipts, primary, differences = {}, [], []
    for dataset in DATASETS:
        path = ROOT/'reports'/dataset/'completion.json'
        receipt = metadata(path)
        receipts[dataset] = dict(paired=receipt['paired'], sha256=sha(path))
        for name, digest in receipt['files'].items():
            verified(path.parent/name, digest)
        for name,frames in [('seed_mean_metrics.csv',primary),('seed_mean_paired_differences.csv',differences)]:
            data = pd.read_csv(path.parent/name)
            frames.append(data[(data.scope=='paired_main') & (data.group==receipt['primary_group'])])
    means = pd.concat(primary)
    deltas = pd.concat(differences)
    assert len(means[['detector','dataset']].drop_duplicates()) == 30
    matrix = deltas[deltas.reference==NATIVE].pivot(index='detector',columns='dataset',values='delta_BACC').reindex(
        index=DISPLAY,columns=DATASETS)
    assert not matrix.isna().any().any()
    rows = []
    for detector in DISPLAY:
        values = means[means.detector==detector].groupby('method')['BACC'].mean()
        rows.append(dict(detector=detector, d=freeze['d'], qualities=freeze['qualities'][detector],
                         baseline_BACC=float(values[NATIVE]), R33_BACC=float(values[METHOD]),
                         average_delta_BACC=float(matrix.loc[detector].mean()),
                         positive_datasets=int((matrix.loc[detector]>0).sum())))
    goal = pd.DataFrame(rows)
    count = int((goal.average_delta_BACC>0).sum())
    outputs = {'goal_summary.csv':goal, 'delta_BACC_matrix.csv':matrix.reset_index(),
               'primary_30_cells_metrics.csv':means, 'primary_30_cells_paired_differences.csv':deltas,
               'equal_weight_30_cells_summary.csv':means.groupby('method',as_index=False)[list(RATES)].mean(),
               'equal_weight_30_cells_deltas.csv':deltas.groupby('reference',as_index=False)[
                   [f'delta_{name}' for name in RATES]].mean()}
    for name, frame in outputs.items():
        frame.to_csv(ROOT/name,index=False)
    anchor = 'historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(R29/anchor, metadata(R29/'completion.json')['files'][anchor]), ROOT/anchor)
    training_figures()
    report = '# R33 固定八档外测\n\n'
    report += '| 鉴伪器 | 共同 d | 固定八档 | 原图 BACC | R33 BACC | ΔBACC（百分点） | 提升数据集数 |\n'
    report += '|---|---:|---|---:|---:|---:|---:|\n'
    for r in rows:
        report += (f"| {DISPLAY[r['detector']]} | {r['d']:.2f} | {', '.join(map(str,r['qualities']))} | "
                   f"{100*r['baseline_BACC']:.2f}% | {100*r['R33_BACC']:.2f}% | "
                   f"{100*r['average_delta_BACC']:+.2f} | {r['positive_datasets']}/6 |\n")
    failures = '、'.join(f"{DISPLAY[r['detector']]} {100*r['average_delta_BACC']:+.2f} 个百分点"
                        for r in rows if r['average_delta_BACC'] <= 0)
    report += f'\n五个鉴伪器中有 {count} 个六数据集平均 ΔBACC 严格为正，'+('达到' if count==5 else '未达到')+' 5/5。'
    if failures:
        report += f'持平或下降的鉴伪器为 {failures}。'
    dev = next(row for row in freeze['comparison'] if row['d']==freeze['d'])['positive_detectors']
    report += f'\n\nDDA 开发侧获选候选有 {dev}/5 个鉴伪器平均 ΔBACC 严格为正。'
    report += ('0 为真图，1 为假图。全部主要对照使用高分判假及严格 p_fake > 0.5。'
               'Chameleon 使用汇总，其余数据集采用组等权宏平均。'
               'FatFormer 和 C2P-CLIP 的 R05 完整框架为历史重训版本。历史 R05 FPR5% 操作点单列。'
               '完整原始分数、逐种子和逐组指标、TPR/FPR 变化、失败样本见各数据集文件。\n')
    (ROOT/'REPORT_ZH.md').write_text(report,encoding='utf-8')
    files = [*outputs,anchor,'REPORT_ZH.md','learning_curves.png','candidate_comparison.csv','training_details.csv',
             'epoch_metrics.csv','development_seed_mean_paired_differences.csv']
    dump(ROOT/'completion.json',dict(status='COMPLETE', UTC=utc(), positive_detectors=count, achieved=count==5,
         selected_d=freeze['d'], development_positive_detectors=dev, goal=rows, reports=receipts,
         files={name:sha(ROOT/name) for name in files}))


if __name__ == '__main__':
    external_lock()
    parser = ArgumentParser()
    parser.add_argument('dataset',choices=[*DATASETS,'all'])
    args = parser.parse_args()
    if args.dataset == 'all':
        finish()
    else:
        summarize(args.dataset)
