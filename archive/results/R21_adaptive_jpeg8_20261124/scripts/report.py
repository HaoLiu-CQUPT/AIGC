from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from data import DA, R16, R20, dataset_inputs
from external import ALIGNED, NATIVE, OLD, metric_rows, paired, prior_r11
from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from statistics_r21 import COUNTS, RATES

SUMMARY = {'native_full':'原图原分类头（Baseline）', 'fixed':'Conv1d · 1 层 × 核 3（固定八档）',
           'feature_first':'先提特征再选八档', 'light_first':'先用轻量信息选八档，再提特征'}
DISPLAY = ['ACC', 'AP', 'BACC', 'AUC']


def development_scores(catalog):
    prior = 'per_seed_generator_metrics.csv'
    upstream = pd.read_csv(verified(R16/prior, metadata(R16/'completion.json')['files'][prior]))
    output, comparisons, missing = [], [], []
    for detector in CFG['detectors']:
        records, valid, _, _, _ = dataset_inputs(detector, DA)
        indices = np.flatnonzero(valid & np.array([row['role']=='validation' for row in records]))
        scores = {}
        for item in catalog:
            if item['detector'] != detector:
                continue
            score_path = verified(ROOT/item['task']/'validation.npz', item['files']['validation.npz'])
            with np.load(score_path) as saved:
                assert np.array_equal(saved['index'], indices)
                assert np.array_equal(saved['label'], [records[index]['label'] for index in indices])
                scores[item['variant'], item['seed']] = saved['score'].copy()
        if detector in ('univfd', 'rine4'):
            for key, value in prior_r11(detector, DA).items():
                assert value.shape == valid.shape and np.isfinite(value[indices]).all()
                scores[key] = value[indices]
        _, new = metric_rows(detector, DA, indices, records, scores)
        frame = pd.DataFrame(new)
        old = upstream[(upstream.detector==detector)&(upstream.dataset==DA)&upstream.method.isin([NATIVE, ALIGNED, OLD])]
        for _, row in old.iterrows():
            key = row['method'], row['seed']
            if key in scores:
                replay = frame[(frame.method==key[0])&(frame.seed==key[1])].iloc[0]
                assert all(replay[metric]==row[metric] for metric in COUNTS)
            else:
                missing.append(dict(detector=detector, method=key[0], seed=int(key[1]), metric='AP',
                                    reason='Verified same-split legacy metrics available, per-image validation score not located'))
                values = {name:row[name] for name in frame.columns}
                frame = pd.concat([frame,pd.DataFrame([values])],ignore_index=True)
        output.append(frame)
        comparisons.append(paired(frame))
    return output, comparisons, missing


def main():
    lock()
    frozen = metadata(ROOT/'development_freeze.json')
    catalog = metadata(verified(ROOT/'model_catalog.json', frozen['catalog_sha256']))
    frames, comparisons, missing = development_scores(catalog)
    external = []
    for detector in CFG['detectors']:
        for dataset in CFG['datasets']:
            folder = ROOT/'evaluation'/detector/dataset
            result = metadata(folder/'summary.json')
            external.append(result)
            frames.append(pd.read_csv(verified(folder/'metrics.csv', result['files']['metrics.csv'])))
            comparisons.append(pd.read_csv(verified(folder/'paired.csv', result['files']['paired.csv'])))
    metrics = pd.concat(frames, ignore_index=True)
    deltas = pd.concat(comparisons, ignore_index=True)
    metrics.to_csv(ROOT/'per_seed_generator_metrics.csv', index=False)
    deltas.to_csv(ROOT/'per_seed_paired_differences.csv', index=False)
    means = metrics.groupby(['dataset','detector','scope','group','method'],sort=False)[list(RATES)].mean().reset_index()
    means.to_csv(ROOT/'seed_mean_metrics.csv', index=False)
    summary = ['# R21：外测四方法对照', '', '生成器等权宏平均（%），每个训练方法取三 seed 均值；原头是单个冻结模型。',
               'A01 为已见历史共同样本，GenImage 为排除 DDA 开发重叠的范围，均非新盲测。固定严格 p_fake > 0.5。', '']
    for dataset in CFG['datasets']:
        summary.extend([f'## {dataset}', ''])
        for detector in CFG['detectors']:
            table = means[(means.dataset==dataset)&(means.detector==detector)&(means.group=='MACRO')].set_index('method')
            summary.extend([f'**{detector}**', '', '| 方法 | ACC | AP | BACC | AUC |', '|---|---:|---:|---:|---:|'])
            for method, label in SUMMARY.items():
                values = ' | '.join(f'{table.loc[method, name]*100:.2f}' for name in DISPLAY)
                summary.append(f'| {label} | {values} |')
            summary.append('')
    (ROOT/'FOUR_METHODS_ZH.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    rows = [{key:item[key] for key in ('detector','variant','seed','train_images','val_images','train_content_groups',
             'val_content_groups','calibration_images','executed_epochs','selected_epoch','early_stopped','steps','seconds','parameters')}
             for item in catalog]
    pd.DataFrame(rows).to_csv(ROOT/'training_details.csv', index=False)
    histories = [pd.read_csv(verified(ROOT/item['task']/'history.csv',item['files']['history.csv'])).assign(
                    detector=item['detector'], method=item['variant'], seed=item['seed']) for item in catalog]
    pd.concat(histories,ignore_index=True).to_csv(ROOT/'epoch_metrics.csv',index=False)
    name = 'historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(R20/name,metadata(R20/'completion.json')['files'][name]),ROOT/name)
    report_names = ['FOUR_METHODS_ZH.md','per_seed_generator_metrics.csv','per_seed_paired_differences.csv',
                    'seed_mean_metrics.csv','training_details.csv','epoch_metrics.csv',name]
    dump(ROOT/'completion.json', dict(status='COMPLETE', trained_tasks=len(catalog), external=external,
         missing_development_score_metrics=missing, files={file:sha(ROOT/file) for file in report_names}))


if __name__ == '__main__':
    main()
