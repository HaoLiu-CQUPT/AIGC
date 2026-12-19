from pathlib import Path
import shutil

import pandas as pd

from evaluate import NATIVE, NEW, R05, RATES, SCOPES
from preflight import R13, VARIANT, reference_catalog
from r07_common import CFG, ROOT, dump, lock, sha
from sources import read, verified

NAMES = {'dda':'DDA','univfd':'UnivFD','rine4':'RINE','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}
DATA = {'dda_validation':'DDA 验证集','a01':'AIGCDetectBenchmark','genimage':'GenImage'}


def collect():
    metrics, pairs = [], []
    for det in CFG['detectors']:
        folder = ROOT/'evaluation'/det
        receipt = read(folder/'summary.json')
        assert receipt['status']=='COMPLETE' and receipt['models']==3
        for dataset in SCOPES:
            a,b = [f'{dataset}_{suffix}.csv' for suffix in ('metrics','paired')]
            metrics.append(pd.read_csv(verified(folder/a,receipt['files'][a])))
            pairs.append(pd.read_csv(verified(folder/b,receipt['files'][b])))
    m,p = pd.concat(metrics,ignore_index=True),pd.concat(pairs,ignore_index=True)
    assert len(m)==1500 and len(p)==1350
    return m,p


def summaries(m,p):
    metric_keys = ['dataset','scope','detector','method','group']
    delta_keys = ['dataset','scope','detector','reference','group']
    deltas = ['delta_'+k for k in RATES]
    mt = m.groupby(metric_keys,sort=True)[RATES].mean().reset_index()
    pt = p.groupby(delta_keys,sort=True)[deltas].mean().reset_index()
    for table,keys,values in ((mt,metric_keys,RATES),(pt,delta_keys,deltas)):
        pooled_keys = [k for k in keys if k!='detector']
        counts = table.groupby(pooled_keys).detector.nunique()
        assert (counts==5).all()
        pooled = table.groupby(pooled_keys)[values].mean().reset_index().assign(detector='five_detector_equal')
        pd.concat([table,pooled],ignore_index=True).to_csv(
            ROOT/('metric_summary.csv' if table is mt else 'paired_delta_summary.csv'),index=False)
    return pd.read_csv(ROOT/'metric_summary.csv'),pd.read_csv(ROOT/'paired_delta_summary.csv')


def training():
    catalog = [(VARIANT,item) for item in reference_catalog().values()]
    catalog.extend((NEW,item) for item in read(ROOT/'model_catalog.json'))
    detail = []
    for version, item in catalog:
        task = Path(item['task'])
        result = read(verified(task/'result.json',item['hashes']['result.json']))
        hist = pd.read_csv(verified(task/'history.csv',item['hashes']['history.csv']))
        epoch = item['epoch']
        selected = hist.loc[hist.epoch==epoch].iloc[0]
        info = {k:v for k,v in result.items() if k!='selections'}
        columns = ['train_BACC','validation_BACC','train_BCE','validation_BCE']
        detail.append(dict(info,method=version,selected_epoch=epoch,
                           min_validation_BCE_epoch=int(hist.loc[hist.validation_BCE.idxmin(),'epoch']),
                           **{f'selected_{k}':selected[k] for k in columns}))
    frame = pd.DataFrame(detail)
    frame.to_csv(ROOT/'training_details.csv',index=False)
    return frame


def pct(x):
    return f'{100*x:.3f}'


def delta(x):
    return f'{100*x:+.3f}'


def write_report(m,p,t,scalers):
    ix = m.set_index(['dataset','detector','method','group'])
    dx = p.set_index(['dataset','detector','reference','group'])
    out = ['# 八档差分 TCN 去 VAE + Lsup · scaler 配对实验',
           '', '五个冻结鉴伪器的三个种子均完成训练与冻结评测。新 scaler 每个鉴伪器拟合一套，'
           '将同一份 DDA 训练集的 50,000 张原图及 J75/70/65/60/55/50/45/40 的冻结特征合并估计，'
           '每套 450,000 条特征向量。R13 当前版使用同一训练集的原图、J80、R21 拟合。'
           '两版实际训练输入均为原图与八档 JPEG，验证和外测样本未用于拟合。', '',
           '标签 0 为真图，1 为假图。统一使用固定阈值，严格 fake logit > 0 判假，等价于 p_fake > 0.5。'
           '外测先在每个鉴伪器、种子内做生成器等权 MACRO，再对三个种子、五个鉴伪器等权取均值。'
           'DDA 验证集用 ALL，所有混淆计数保留到各生成器与 ALL 的逐种子明细。', '',
           '| 数据集 | 原图原头 BACC | R05 BACC | R13 BACC | 新 scaler BACC | 对 R13 ΔBACC | 对原头 ΔBACC | 对 R05 ΔBACC |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for dataset, name in DATA.items():
        group = 'ALL' if dataset=='dda_validation' else 'MACRO'
        tm = (dataset,'five_detector_equal')
        metrics = [pct(ix.loc[(*tm,method,group),'BACC']) for method in (NATIVE,R05,VARIANT,NEW)]
        diffs = [delta(dx.loc[(*tm,ref,group),'delta_BACC']) for ref in (VARIANT,NATIVE,R05)]
        out.append('| '+' | '.join([name,*metrics,*diffs])+' |')
    out.extend(['', '分数单位为 %，差值单位为百分点。', ''])
    for dataset,name in DATA.items():
        group = 'ALL' if dataset=='dda_validation' else 'MACRO'
        out.extend([f'## {name}', '',
                    '| 鉴伪器 | R13 BACC | 新 scaler BACC | ΔAUC | ΔAP | ΔACC | ΔBACC | ΔTNR | ΔTPR | ΔFPR | ΔPrecision | ΔF1 |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for det,label in NAMES.items():
            key = (dataset,det)
            row = dx.loc[(*key,VARIANT,group)]
            fields = ['AUC','AP','ACC','BACC','TNR','TPR','FPR','precision','F1']
            out.append('| '+' | '.join([label,pct(ix.loc[(*key,VARIANT,group),'BACC']),
                                        pct(ix.loc[(*key,NEW,group),'BACC']),
                                        *[delta(row['delta_'+k]) for k in fields]])+' |')
        out.append('')
    new = t[t.method==NEW]
    old = t[t.method==VARIANT]
    out.extend(['## 训练与适用范围', '',
                '每个鉴伪器使用 50,000 张训练图（24,996 个内容组）及 5,000 张验证图（2,500 组），真伪各半。'
                '种子为 20261014、20261015、20261016。只联合更新外挂的投影、JPEG 差分 TCN、融合 MLP。'
                'Adam 学习率 0.001，weight decay 0.01，batch 64，每轮 782 步，恒定学习率。'
                '损失为 BCE + λLsup，温度 0.1，λ 前 31 轮从 0 线性升至 0.1，随后保持 0.1。'
                '最多 500 轮，验证 BACC 最高轮入选，同分优先较低 BCE，再优先较早轮次。'
                '连续 30 轮无严格 BACC 提升即早停，无独立校准集。', '',
                f'15 个新任务实际训练 {int(new.epochs_executed.min())}–{int(new.epochs_executed.max())} 轮，'
                f'优化步骤合计 {int(new.optimizer_steps.sum()):,}。各任务训练及验算计时相加为 {new.seconds.sum()/60:.1f} 分钟，'
                f'R13 对应任务合计为 {old.seconds.sum()/60:.1f} 分钟。'
                f'五套 scaler 拟合计时相加为 {sum(v["fit_seconds"] for v in scalers)/60:.2f} 分钟。'
                '以上累计计时包含并行任务的重叠时间。', '',
                'AIGCDetectBenchmark 固定使用 17 个生成器的 152,581 张历史共同有效图，已排除 17 张历史无效样本。'
                'GenImage 固定使用全部 8 个生成器，排除与 DDA 开发集已知重叠的 9 张后为 99,991 张。'
                '没有新增失败或样本排除。两套测试基准均已见，部分内容重叠。'
                'DDA 验证的原头和 R05 缺少本实验可核验的 AP，明细对应列留空。'
                'FatFormer 和 C2P-CLIP 的 R05 参照使用此前在相应鉴伪器上重训的 R05 完整结构。'
                '单列的 R05 历史 dev FPR5 表使用开发侧校准的阈值。', ''])
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(out),encoding='utf-8')


def main():
    lock()
    m,p = collect()
    m.to_csv(ROOT/'per_seed_generator_metrics.csv',index=False)
    p.to_csv(ROOT/'paired_differences.csv',index=False)
    mt,pt = summaries(m,p)
    t = training()
    scalers = [read(ROOT/'scalers'/f'{d}.json') for d in CFG['detectors']]
    pd.DataFrame(scalers).to_csv(ROOT/'scaler_details.csv',index=False)
    shutil.copyfile(R13/'historical_r05_dev_fpr5.csv',ROOT/'historical_r05_dev_fpr5.csv')
    write_report(mt,pt,t,scalers)
    files = [f for f in ROOT.iterdir() if f.suffix=='.csv' or f.name=='REPORT_ZH.md']
    dump(ROOT/'completion.json',dict(status='COMPLETE',trained_tasks=15,detectors=5,
                                     metrics_rows=len(m),pairs_rows=len(p),
                                     files={f.name:sha(f) for f in files}))


if __name__ == '__main__':
    main()
