from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from evaluate import COUNTS, OLD
from r07_common import CFG, ROOT, SOURCE, dump, lock, sha
from r07_metrics import MEASURES
from sources import read, verified

METHODS = [
    ('native_full','原图原分类头'), (OLD,'R05 完整框架'),
    ('single_j80','单档 J80 · BCE'), ('concat12_bce','12 档差分拼接 · BCE'),
    ('tcn12_raw_bce','12 档直接特征 TCN · BCE'), ('tcn12_bce','12 档差分 TCN · BCE'),
    ('tcn12_supcon','12 档差分 TCN + Lsup'), ('tcn12_relative','12 档差分 TCN + Lrel'),
    ('tcn12_both','12 档差分 TCN + Lsup + Lrel'), ('tcn8_bce','八档差分 TCN · BCE'),
    ('tcn8_supcon','八档差分 TCN + Lsup'), ('tcn8_relative','八档差分 TCN + Lrel'),
    ('tcn8_both','八档差分 TCN + Lsup + Lrel'), ('tcn12_no_vae_bce','12 档差分 TCN 去 VAE · BCE'),
]
DETECTORS = {'dda':'DDA','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}


def main():
    lock()
    tables, deltas = [], []
    for det in CFG['detectors']:
        folder = ROOT/'evaluation'/det
        summary = read(folder/'summary.json')
        assert summary['status']=='COMPLETE' and summary['models']==36
        for fn,digest in summary['files'].items():
            frame = pd.read_csv(verified(folder/fn,digest))
            (tables if fn.endswith('_metrics.csv') else deltas).append(frame)
    metrics, delta = pd.concat(tables,ignore_index=True), pd.concat(deltas,ignore_index=True)
    keys = ['dataset','detector','method','group']
    assert not metrics.duplicated(keys+['seed']).any()
    assert not delta.duplicated(keys+['seed','reference']).any()
    assert np.allclose(metrics.BACC,(metrics.TNR+metrics.TPR)/2)
    counted = metrics.dropna(subset=['N'])
    assert (counted[['TN','FP','FN','TP']].sum(axis=1)==counted.N).all()
    metrics.to_csv(ROOT/'per_seed_generator_metrics.csv',index=False)
    delta.to_csv(ROOT/'paired_differences.csv',index=False)
    summary = metrics.groupby(keys)[MEASURES].mean().reset_index()
    metrics.groupby(keys)[MEASURES].agg(['mean','std']).to_csv(ROOT/'seed_summary.csv')
    dc = ['delta_'+k for k in MEASURES+COUNTS]
    delta.groupby(keys+['reference'])[dc].mean().reset_index().to_csv(ROOT/'difference_summary.csv',index=False)
    a01 = summary[(summary.dataset=='a01')&(summary.group=='MACRO')]
    main_rows = []
    for det in CFG['detectors']:
        for method,name in METHODS:
            r = a01[(a01.detector==det)&(a01.method==method)].iloc[0]
            label = name if method!=OLD else '冻结 R05 完整框架' if det=='dda' else 'R05 完整框架 · 重训'
            main_rows.append(dict(detector=DETECTORS[det],method=method,label=label,
                                  **{key:r[key] for key in MEASURES}))
    assert len(main_rows)==42
    pd.DataFrame(main_rows).to_csv(ROOT/'A01_MACRO_14methods.csv',index=False)
    metrics[(metrics.group=='ALL')&metrics.seed.isin([0,CFG['seeds'][0]])].to_csv(ROOT/'primary_seed_ALL_confusion.csv',index=False)
    historical = pd.read_csv(SOURCE/'summary_metrics.csv',dtype={'size':str})
    h = historical[(historical.detector=='dda')&(historical.group=='MACRO')&(historical.operating_point=='dev_fpr5')]
    h = h[(h.method=='original_head_full')|((h.method=='full_response')&(h['size']=='50000'))]
    assert len(h)==2
    h.to_csv(ROOT/'historical_dda_r05_dev_fpr5.csv',index=False)

    freeze = read(ROOT/'development_freeze.json')
    catalog = read(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    details = []
    for det in CFG['detectors']:
        fig,axes = plt.subplots(2,2,figsize=(16,9))
        for item in catalog:
            if item['detector']!=det:
                continue
            task = Path(item['task'])
            r = read(verified(task/'result.json',item['hashes']['result.json']))
            history = pd.read_csv(verified(task/'history.csv',item['hashes']['history.csv']))
            selected = history[history.epoch==item['epoch']].iloc[0]
            details.append({k:v for k,v in r.items() if k!='selections'} | dict(
                reused=item['reused'],selected_epoch=item['epoch'],selected_train_BACC=selected.train_BACC,
                selected_validation_BACC=selected.validation_BACC,selected_train_BCE=selected.train_BCE,
                selected_validation_BCE=selected.validation_BCE,history=str(task/'history.csv')))
            if item['seed']==CFG['seeds'][0]:
                for ax,col in zip(axes.flat,['train_BCE','validation_BCE','train_BACC','validation_BACC']):
                    ax.plot(history.epoch,history[col],label=item['method'])
                    ax.set(title=col,xlabel='epoch')
        axes[0,0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(ROOT/f'learning_curves_{det}.png',dpi=150)
        plt.close(fig)
    pd.DataFrame(details).to_csv(ROOT/'training_details.csv',index=False)
    report = [
        '# R12 AIGCDetectBenchmark 官方测试集 14 行对照',
        'DDA、FatFormer、C2P-CLIP 开发及外测均完成。90 个新增训练任务、18 个同流程冻结模型。A01 已见，17 个生成器、152,581 张共同有效图，保留历史排除 17 张，新增排除 0。标签 0 真、1 假，固定严格 p_fake>0.5。',
        '指标为三 seed 的生成器等权 MACRO 百分比，原图原分类头为单个冻结模型。DDA 使用历史冻结 R05，FatFormer 和 C2P-CLIP 使用各自重训的 R05 完整框架。去 VAE 复用固定 scaler，逐图重建分支已移除。八档 TCN 与启用的 Lrel 仅用 J75–J40。',
        '|鉴伪器|方法|'+'|'.join(MEASURES)+'|',
        '|'+'|'.join(['---']*(2+len(MEASURES)))+'|',
    ]
    for r in main_rows:
        report.append('|'+r['detector']+'|'+r['label']+'|'+'|'.join(f'{100*r[k]:.2f}' for k in MEASURES)+'|')
    report += ['', '相对原头、R05 和直接消融参照的全指标差值见 paired_differences.csv。逐 seed、逐生成器、MACRO、ALL 及整数混淆矩阵见 per_seed_generator_metrics.csv。DDA 验证与外测数据用 dataset 列区分。',
               '训练实际样本、内容组、选中与执行 epoch、耗时及步数见 training_details.csv，逐 epoch 指标和损失保存在任务历史。历史 DDA R05 dev_fpr5 单列在 historical_dda_r05_dev_fpr5.csv。']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    dump(ROOT/'completion.json',dict(status='COMPLETE',newly_trained=90,reused=18,
                                     a01_rows_per_detector=14,metric_rows=len(metrics),difference_rows=len(delta),
                                     report_sha256=sha(ROOT/'REPORT_ZH.md')))


if __name__ == '__main__':
    main()
