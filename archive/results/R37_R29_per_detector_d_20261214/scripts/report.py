from pathlib import Path
import shutil
import sys

from r07_common import CFG, ROOT, SOURCE, dump, lock, metadata, sha, verified
from shared import ADAPTIVE, DA, METHOD, R21, dataset_inputs
from external import ALIGNED, NATIVE, OLD, metric_rows, prior_r11
from statistics_r21 import COUNTS, RATES

import numpy as np
import pandas as pd

REFERENCES = [(NATIVE, 0), (ALIGNED, 0), *((method, seed)
              for method in (OLD, 'fixed', 'feature_first') for seed in CFG['seeds'])]
LABELS = {'R29_fixed_validation':'R29 固定八档验证', NATIVE:'原图原头', ALIGNED:'对齐原图原头', OLD:'R05 完整框架', 'fixed':'R21 固定八档',
          'feature_first':'R21 先提特征再选八档', METHOD:'R37 固定八档验证', ADAPTIVE:'R37 自适应外测'}


def development_baselines(detector, records, indices, labels):
    if detector in ('univfd', 'rine4'):
        result = {key:value[indices] for key, value in prior_r11(detector, DA).items()}
    elif detector == 'dda':
        folder = SOURCE/'features'/detector
        raw = np.load(verified(folder/'raw_logits.npy', metadata(folder/'summary.json')['raw_array_sha256']), mmap_mode='r')
        source_indices = np.array([records[i]['R05_index'] for i in indices])
        result = {(NATIVE, 0):raw[source_indices, 3], (ALIGNED, 0):raw[source_indices, 0]}
        folder = Path(CFG['r09'])/'old_validation'/detector
        receipt = metadata(folder/'summary.json')
        assert receipt['valid'] == len(indices) and receipt['frozen_R05_replayed']
        for seed in CFG['seeds']:
            result[OLD, seed] = np.load(folder/f'R05_seed{seed}_scores.npy', mmap_mode='r')[indices]
    else:
        base = Path(CFG['r08'])
        result = {}
        for row in metadata(base/'development_evaluation'/detector/'conditions.json'):
            method = OLD if row['method'] == 'r05_legacy_bce' else row['method']
            key = method, row['seed']
            if key in REFERENCES:
                result[key] = np.load(verified(base/row['score_path'], row['score_sha256']), mmap_mode='r')[indices]
    expected = metadata(R21/'development_freeze.json')
    for row in metadata(verified(R21/'model_catalog.json', expected['catalog_sha256'])):
        key = row['variant'], row['seed']
        if row['detector'] == detector and key in REFERENCES:
            archive = verified(R21/row['task']/'validation.npz', row['files']['validation.npz'])
            with np.load(archive) as saved:
                assert np.array_equal(saved['index'], indices) and np.array_equal(saved['label'], labels)
                result[key] = saved['score'].copy()
    assert set(result) == set(REFERENCES), (detector, result.keys())
    return result


def development_scores(detector, catalog):
    records, valid, _, _, _ = dataset_inputs(detector, DA)
    indices = np.flatnonzero(valid & np.array([r['role'] == 'validation' for r in records]))
    labels = np.array([records[i]['label'] for i in indices])
    values = development_baselines(detector, records, indices, labels)
    prior = Path(CFG['r29'])
    freeze = metadata(prior/'development_freeze.json')
    for old in metadata(verified(prior/'model_catalog.json',freeze['catalog_sha256'])):
        if old['detector'] == detector:
            with np.load(verified(prior/old['task']/'validation.npz',old['files']['validation.npz'])) as saved:
                assert np.array_equal(saved['index'],indices) and np.array_equal(saved['label'],labels)
                values['R29_fixed_validation',old['seed']] = saved['score'].copy()
    for row in catalog:
        if row['detector'] == detector:
            with np.load(verified(ROOT/row['task']/'validation.npz', row['files']['validation.npz'])) as saved:
                assert np.array_equal(saved['index'], indices) and np.array_equal(saved['label'], labels)
                values[METHOD, row['seed']] = saved['score'].copy()
    return metric_rows(detector, DA, indices, records, values)[1]


def external_scores(dataset, detector, indices):
    records, _, _, _, receipt = dataset_inputs(detector, dataset)
    labels = np.array([records[index]['label'] for index in indices])
    sources = [(R21/'evaluation'/detector/dataset, REFERENCES),
               (ROOT/'evaluation'/detector/dataset, [(method, seed) for method in (METHOD, ADAPTIVE) for seed in CFG['seeds']])]
    values = {}
    for source, conditions in sources:
        summary = metadata(source/'summary.json')
        assert summary['manifest_sha256'] == receipt['manifest_sha256']
        name = 'scores_and_choices.npz'
        with np.load(verified(source/name, summary['files'][name])) as saved:
            offsets = np.searchsorted(saved['index'], indices)
            assert np.array_equal(saved['index'][offsets], indices) and np.array_equal(saved['label'][offsets], labels)
            for method, seed in conditions:
                values[method, seed] = saved[f'score_{method}_{seed}'][offsets]
    return metric_rows(detector, dataset, indices, records, values)[1]


def compare(frame):
    lookup = frame.set_index(['method', 'seed', 'group'])
    pairs = []
    for row in frame[frame.method.isin([METHOD, ADAPTIVE])].itertuples(index=False):
        refs = [*REFERENCES, (METHOD, row.seed)] if row.method == ADAPTIVE else [*REFERENCES, ("R29_fixed_validation", row.seed)]
        for method, seed in refs:
            if seed in (0, row.seed):
                baseline = lookup.loc[(method, seed, row.group)]
                assert row.N == baseline.N
                names = ('detector', 'dataset', 'scope', 'group', 'method', 'seed')
                pairs.append(dict(**{name:getattr(row, name) for name in names}, reference=method,
                                  reference_seed=seed,
                                  **{f'delta_{k}':getattr(row, k)-baseline[k] for k in (*COUNTS, *RATES)}))
    return pd.DataFrame(pairs)


def write_report(name, means, training, coverage):
    lines = ['# R37 JPEG 概率差首次越线实验', '',
             '0 为真图，1 为假图。分数越高越倾向于假，判假使用严格 p_fake > 0.5。'
             'R05 为历史完整框架，FatFormer 和 C2P-CLIP 使用历史重训版本。', '',
             '训练采用 R21 固定路径、BCE 加逐渐增权的 SupCon、Adam 0.001 和 weight decay 0.01。'
             'batch 64，最多 500 epoch，无学习率调度。验证 BACC 停滞 30 epoch 后早停。'
             '验证 BACC 最高、BCE 最低及更早 epoch 依次用于选定权重。'
             '实际 epoch、训练步数和耗时见 training_details.csv，学习曲线的逐 epoch 数值见 epoch_metrics.csv。', '']
    shown = ['AUC','ACC','BACC','TNR','TPR','FPR','AP','precision','F1']
    for (dataset, detector), table in means.groupby(['dataset','detector'], sort=False):
        group = 'ALL' if dataset == DA else 'MACRO'
        table = table[table.group == group].set_index('method')
        pilot = metadata(ROOT/'pilot'/detector/'result.json')
        audit = pilot['audit']
        lines.extend([f'## {dataset} · {detector}', '',
             f"d={pilot['d']}，统一 Q={pilot['initial_quality']}。开发审查 {audit['images']} 张，"
             f"精确命中 {audit['exact_match']} 张，误差在 3 个质量点内 {audit['within_3']} 张，"
             f"回退 {audit['binary_fallback']} 张，越线后回落 {audit['reversals']} 张，"
             f"平均探测 {audit['mean_probes']:.2f} 次。", '',
             '| 方法 | '+' | '.join(shown)+' |', '|---|'+'---:|'*len(shown)])
        for method, label in LABELS.items():
            if method in table.index:
                lines.append('| '+label+' | '+' | '.join(f'{100*table.loc[method, metric]:.2f}' for metric in shown)+' |')
        if dataset != DA:
            lines.append('')
            for method in (METHOD, ADAPTIVE):
                row = table.loc[method]
                native, old = table.loc[NATIVE], table.loc[OLD]
                lines.append(f"- {LABELS[method]}相对原头的 TPR/FPR 变化为 "
                             f"{100*(row.TPR-native.TPR):+.2f}/{100*(row.FPR-native.FPR):+.2f} 个百分点，"
                             f"相对 R05 为 {100*(row.TPR-old.TPR):+.2f}/{100*(row.FPR-old.FPR):+.2f} 个百分点。")
        lines.append('')
    lines.extend(['A01 为已见历史共同样本。训练方法的宏平均表取三种子均值。逐 seed、逐生成器、宏平均与汇总指标、'
                  '可定义的 TN、FP、FN、TP 以及完整配对差值见 CSV。历史 R05 dev_fpr5 单独归档。'])
    if coverage:
        lines.extend(['', '## 外测覆盖和速度', ''])
        for dataset, summary in coverage.items():
            lines.append(f"- {dataset} 五鉴伪器共同有效样本 {summary['common']} 张。")
            for detector, stats in summary['detectors'].items():
                speed = stats['speed']
                factor = speed['seconds']['R21_feature_first']/speed['seconds'][ADAPTIVE]
                lines.append(f"- {detector} 新排除 {len(stats['exclusions'])} 张，全量逐图平均 JPEG 前向 "
                             f"{stats['mean_adaptive_jpeg_forwards']:.2f} 次，回退 {stats['search_fallbacks']} 张。"
                             f"同机开发审查批处理计时中，R21 用时是 R29 自适应的 {factor:.2f} 倍。")
    (ROOT/name).write_text('\n'.join(lines)+'\n', encoding='utf-8')


def report(development_only):
    freeze = metadata(ROOT/'development_freeze.json')
    catalog = metadata(verified(ROOT/'model_catalog.json', freeze['catalog_sha256']))
    rows = []
    for detector in CFG['detectors']:
        rows.extend(development_scores(detector, catalog))
    coverage = {}
    if not development_only:
        for dataset in CFG['datasets']:
            common = None
            info = {}
            for detector in CFG['detectors']:
                folder = ROOT/'evaluation'/detector/dataset
                receipt = metadata(folder/'summary.json')
                name = 'scores_and_choices.npz'
                with np.load(verified(folder/name, receipt['files'][name])) as saved:
                    indices = saved['index']
                common = indices if common is None else np.intersect1d(common, indices, assume_unique=True)
                name = 'development_speed.json'
                info[detector] = dict(receipt, speed=metadata(verified(folder/name, receipt['files'][name])))
            coverage[dataset] = dict(common=len(common), detectors=info)
            for detector in CFG['detectors']:
                rows.extend(external_scores(dataset, detector, common))
    frame = pd.DataFrame(rows)
    comparisons = pd.concat([compare(group) for _, group in frame.groupby(['dataset','detector'], sort=False)])
    means = frame.groupby(['dataset','detector','scope','group','method'], sort=False)[list(RATES)].mean().reset_index()
    delta_means = comparisons.groupby(['dataset','detector','scope','group','method','reference'], sort=False)[
        [f'delta_{metric}' for metric in (*COUNTS, *RATES)]].mean().reset_index()
    prefix = 'development_' if development_only else ''
    tables = {'per_seed_generator_metrics.csv':frame, 'per_seed_paired_differences.csv':comparisons,
              'seed_mean_metrics.csv':means, 'seed_mean_paired_differences.csv':delta_means}
    names = []
    for name, table in tables.items():
        table.to_csv(ROOT/(prefix+name), index=False)
        names.append(prefix+name)
    label = 'DEVELOPMENT_ZH.md' if development_only else 'REPORT_ZH.md'
    write_report(label, means, catalog, coverage)
    names.append(label)
    history = 'historical_r05_dev_fpr5.csv'
    if development_only:
        shutil.copyfile(verified(R21/history, metadata(R21/'completion.json')['files'][history]), ROOT/history)
        fields = ['detector','seed','train_images','val_images','train_content_groups','val_content_groups','calibration_images',
                  'executed_epochs','selected_epoch','steps','early_stopped','seconds','parameters','selector_parameters',
                  'crossing_d','initial_quality']
        pd.DataFrame([{k:row[k] for k in fields} for row in catalog]).to_csv(ROOT/'training_details.csv', index=False)
        fits = [pd.read_csv(verified(ROOT/row['task']/'history.csv', row['files']['history.csv'])).assign(
                detector=row['detector'], seed=row['seed'], selected_epoch=row['selected_epoch']) for row in catalog]
        pd.concat(fits).to_csv(ROOT/'epoch_metrics.csv', index=False)
        names += [history, 'training_details.csv','epoch_metrics.csv']
    else:
        names.extend(metadata(ROOT/'development_completion.json')['files'])
    marker = 'development_completion.json' if development_only else 'completion.json'
    dump(ROOT/marker, dict(status='DEVELOPMENT_COMPLETE' if development_only else 'COMPLETE', coverage=coverage,
                         trained_tasks=len(catalog), files={name:sha(ROOT/name) for name in names}))


if __name__ == '__main__':
    lock()
    report(True)
