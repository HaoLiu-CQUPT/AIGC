"""Verify evaluation receipts, consolidate results and report the fixed-threshold comparisons."""
import numpy as np
import pandas as pd

from r07_common import ROOT, dump, lock, sha
from r14_evaluate import COUNTS, DETECTORS, METHODS, METRICS, OLD, read, verify

SCOPE = 'dda_development_disjoint'
INDEX = ['dataset','scope','detector','method','group']


def main():
    lock()
    frames, paired, receipts = [], [], {}
    for detector in DETECTORS:
        folder = ROOT/'evaluation'/detector
        rec = read(folder/'summary.json')
        assert rec['status'] == 'COMPLETE' and rec['models'] == 35
        assert rec['metrics_rows'] == 35*2*11 and rec['paired_rows'] == 63*2*11
        receipts[detector] = rec
        for name, digest in rec['files'].items():
            verify(folder/name,digest)
        frames.append(pd.read_csv(folder/'metrics.csv'))
        paired.append(pd.read_csv(folder/'paired_differences.csv'))
    values, diffs = pd.concat(frames,ignore_index=True), pd.concat(paired,ignore_index=True)
    for key in COUNTS:
        values[key] = values[key].astype('Int64')
        diffs[f'delta_{key}'] = diffs[f'delta_{key}'].astype('Int64')
    concrete = values[values.group.ne('MACRO')]
    assert (concrete.N == concrete.TN+concrete.FP+concrete.FN+concrete.TP).all()
    assert np.allclose(concrete.BACC, (concrete.TNR+concrete.TPR)/2)
    assert np.allclose(concrete.FPR, 1-concrete.TNR)
    means = values.groupby(INDEX,sort=False)[list(METRICS)].mean().reset_index()
    sd = values.groupby(INDEX,sort=False)[list(METRICS)].std().add_suffix('_seed_sd').reset_index()
    means = means.merge(sd,on=INDEX,validate='one_to_one')
    delta = diffs.groupby(INDEX+['reference'],sort=False)[[f'delta_{k}' for k in (*COUNTS,*METRICS)]].mean().reset_index()
    summary = means[means.group.eq('MACRO') & means.method.isin(METHODS)].copy()
    summary['display_detector'] = summary.detector.map(DETECTORS)
    summary['label'] = summary.method.map(METHODS)
    order = {m:i for i,m in enumerate(METHODS)}
    summary = summary.sort_values('method',key=lambda s:s.map(order),kind='stable')
    products = {
        'presentation_data.csv': summary,
        'per_seed_generator_metrics.csv': values,
        'generator_and_all_seed_summary.csv': means,
        'paired_differences.csv': diffs,
        'paired_difference_seed_means.csv': delta,
    }
    for name, table in products.items():
        table.to_csv(ROOT/name,index=False)
    audit = read(ROOT/'audit_summary.json')
    valid = read(ROOT/'common_valid_summary.json')
    n = receipts['dda']['scopes'][SCOPE]
    assert n % 10 == 0 and n == valid['valid']
    text = [
        '# Synthbuster + RAISE-1k 冻结外测',
        '',
        f'评测完成。归档候选 {audit["candidate_rows"]:,} 张，共同有效 {n:,} 张，含 {n//10:,} 张 RAISE-1k 真图和 {n//10*9:,} 张假图。'
        f'输入审计排除 {audit["excluded_prompt_groups"]} 组，推理共同样本排除 {valid["processing_exclusions"]} 张。'
        f'外部内容重叠诊断剩余 {receipts["dda"]["scopes"]["external_overlap_excluded"]:,} 张。',
        '',
        '标签 0 真、1 假，分数越高越假，严格 p_fake > 0.5，即 fake logit > 0。'
        '每个生成器与同一批真图配对，MACRO 为九个生成器等权平均。'
        'ALL 每张真图只计一次，因此有约 1:9 的真假比例。AP 以假图为正类。'
        '外挂各用三个原开发种子，原头用同一冻结模型。评测仅进行冻结推理。',
        '',
        'DDA、UnivFD、RINE 复用历史 R05 权重。FatFormer、C2P-CLIP 使用在各自鉴伪器上重训并冻结的 R05 结构。'
        '历史锚点 historical_r05_dev_fpr5.csv 来自 A01 的 R05 五万训练、三种子、17 生成器 MACRO，使用开发侧 FPR5 校准操作点。'
        '本实验配对差值以 Synthbuster 同样本、固定 0.5 的原头和 R05 为参照。',
        '',
        '审计使用文件及解码像素精确哈希，以及同宽高比的保守 pHash/dHash 候选筛查，覆盖 DDA 开发、A01、GenImage 与 J02/J03 已见记录。'
        '训练细节及逐 epoch 历史索引见 reused_training_details.csv 和 selected_checkpoint_catalog.json。',
    ]
    columns = ('AUC','AP','ACC','BACC','TNR','TPR','FPR','precision','F1')
    for det, title in DETECTORS.items():
        text.extend(['',f'## {title}', '',
                     '| 方法 | '+' | '.join(columns)+' |',
                     '| --- |'+' ---: |'*len(columns)])
        for row in summary[(summary.detector == det)&(summary.scope == SCOPE)].to_dict('records'):
            text.append('| '+row['label']+' | '+' | '.join(f'{100*row[key]:.2f}' for key in columns)+' |')
        text.extend(['','BACC、FPR 与 TPR 的差值为百分点。', '',
                     '| 方法 | 对比原头 ΔBACC | ΔFPR | ΔTPR | 对比 R05 ΔBACC | ΔFPR | ΔTPR |',
                     '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        paired_table = delta[(delta.detector == det)&(delta.scope == SCOPE)&(delta.group == 'MACRO')]
        for method, label in METHODS.items():
            if method in ('native_full',OLD):
                continue
            diff = paired_table[paired_table.method.eq(method)].set_index('reference')
            nums = [f'{100*diff.loc[ref, "delta_"+key]:+.2f}' for ref in ('native_full',OLD)
                    for key in ('BACC','FPR','TPR')]
            text.append('| '+label+' | '+' | '.join(nums)+' |')
    report = ROOT/'REPORT_ZH.md'
    report.write_text('\n'.join(text)+'\n',encoding='utf8')
    dump(ROOT/'completion.json',dict(status='COMPLETE',dataset='Synthbuster + RAISE-1k',
        models=165,detectors=len(DETECTORS),scopes=receipts['dda']['scopes'],
        metric_rows=len(values),paired_rows=len(diffs),test_training=False,
        test_calibration=False,test_selection=False,
        files={name:sha(ROOT/name) for name in [*products,report.name]},receipts=receipts))


if __name__ == '__main__':
    main()
