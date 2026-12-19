"""Write complete paired metrics, actual training feedback and learning curves."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from evaluate import RATES, COUNTS
from inputs import DATASETS
from r07_common import CFG, ROOT, dump, lock, sha
from sources import read, verified


def main():
    lock()
    metric_frames=[]
    pair_frames=[]
    counts={}
    for det in CFG['detectors']:
        folder=ROOT/'evaluation'/det
        receipt=read(folder/'summary.json')
        assert receipt['status']=='COMPLETE'
        counts[det]=receipt['scope_counts']
        for dataset in DATASETS:
            for target,suffix in [(metric_frames,'metrics'),(pair_frames,'paired')]:
                name=f'{dataset}_{suffix}.csv'
                target.append(pd.read_csv(verified(folder/name,receipt['files'][name])))
    m=pd.concat(metric_frames,ignore_index=True)
    p=pd.concat(pair_frames,ignore_index=True)
    assert len(m)==4800 and len(p)==8100,(len(m),len(p))
    m.to_csv(ROOT/'per_seed_generator_metrics.csv',index=False)
    p.to_csv(ROOT/'per_seed_paired_differences.csv',index=False)
    keys=['dataset','scope','detector','scaler','variant','group']
    sm=m.groupby(keys)[RATES].mean().reset_index()
    pk=keys+['reference']
    deltas=['delta_'+k for k in RATES]
    sp=p.groupby(pk)[deltas].mean().reset_index()
    for frame,groupkeys,values,name in [(sm,keys,RATES,'summary_seed_mean.csv'),
                                       (sp,pk,deltas,'paired_seed_mean.csv')]:
        global_keys=[k for k in groupkeys if k!='detector']
        assert (frame.groupby(global_keys).detector.nunique()==5).all()
        global_frame=frame.groupby(global_keys)[values].mean().reset_index().assign(detector='five_detector_equal')
        pd.concat([frame,global_frame],ignore_index=True).to_csv(ROOT/name,index=False)
    freeze=read(ROOT/'development_freeze.json')
    catalog=read(verified(ROOT/'model_catalog.json',freeze['catalog_sha256']))
    training=[]
    histories=[]
    for item in catalog:
        if item['reference']:
            continue
        task=Path(item['task'])
        result=read(verified(task/'result.json',item['hashes']['result.json']))
        hist=pd.read_csv(verified(task/'history.csv',item['hashes']['history.csv']))
        selected=hist[hist.epoch==item['epoch']].iloc[0]
        data={k:v for k,v in result.items() if k!='selections'}
        training.append(dict(data,selected_epoch=item['epoch'],
                             selected_train_BCE=selected.train_BCE,selected_validation_BCE=selected.validation_BCE,
                             selected_train_BACC=selected.train_BACC,selected_validation_BACC=selected.validation_BACC,
                             selected_train_validation_BACC_gap=selected.train_BACC-selected.validation_BACC,
                             minimum_validation_BCE_epoch=int(hist.loc[hist.validation_BCE.idxmin(),'epoch']),
                             rho=result['selections']['bacc']['rho']))
        histories.append(hist.assign(detector=item['detector'],variant=item['variant'],seed=item['seed']))
    t=pd.DataFrame(training)
    assert len(t)==60 and (t.status=='COMPLETE').all()
    t.to_csv(ROOT/'training_details.csv',index=False)
    histories=pd.concat(histories,ignore_index=True)
    histories.to_csv(ROOT/'epoch_training_validation_metrics.csv',index=False)
    curves=ROOT/'learning_curves'
    curves.mkdir(exist_ok=True)
    for det in CFG['detectors']:
        fig,axes=plt.subplots(4,2,figsize=(13,14),constrained_layout=True)
        for row,variant in enumerate(CFG['variants']):
            for color,seed in zip(['tab:blue','tab:orange','tab:green'],CFG['seeds']):
                hist=histories[(histories.detector==det)&(histories.variant==variant)&(histories.seed==seed)]
                selected=int(t.loc[(t.detector==det)&(t.variant==variant)&(t.seed==seed),'selected_epoch'].iloc[0])
                for col,measure in enumerate(['BCE','BACC']):
                    ax=axes[row,col]
                    ax.plot(hist.epoch,hist['train_'+measure],color=color,linestyle='--',label=f'{seed}: train')
                    ax.plot(hist.epoch,hist['validation_'+measure],color=color,label=f'{seed}: val')
                    point=hist[hist.epoch==selected].iloc[0]
                    ax.scatter([selected],[point['validation_'+measure]],color=color,marker='x',zorder=3)
                    ax.set(title=f'{det} / {variant} / {measure}',xlabel='Epoch',ylabel=measure)
                    ax.grid(alpha=.2)
                    if measure=='BCE':ax.set_yscale('symlog',linthresh=.01)
            axes[row,0].legend(fontsize=8,ncol=2)
        fig.savefig(curves/f'{det}.png',dpi=150)
        plt.close(fig)
    old=Path(CFG['r16'])
    anchor='historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(old/anchor,read(old/'completion.json')['files'][anchor]),ROOT/anchor)
    rates=['AUC','AP','ACC','BACC','TNR','TPR','FPR','precision','F1']
    lines=['# R20 质量坐标归一化实验','',
           '60项开发训练与同样本A01/GenImage外测均完成。主方案weighted01与uniform01均固定首尾0、1；'
           '架构、初始化、样本、scaler、训练与选模规则遵循protocol.md。所有指标以相同有效样本配对。',
           '', '0真1假，分数越高越假；严格p_fake>0.5，等价fake logit>0。下表指标单位为%，差值为百分点。'
           '每个鉴伪器/scaler/方法先报告逐seed与逐生成器，再给生成器等权MACRO和种子均值；ALL按样本汇总，'
           '混淆矩阵整数仅在逐seed明细中使用，MACRO计数为空。', '',
           '原头、固定R05、旧等间距TCN与旧加权但未归一化TCN均为对照；weighted01另对uniform01比较。'
           'FatFormer/C2P-CLIP的R05对照是R05结构在相应鉴伪器上的既存重训权重。'
           '历史R05五万训练/三seed/17生成器/dev_fpr5锚点见historical_r05_dev_fpr5.csv；'
           '它使用历史开发侧FPR5校准，仅作回顾，不与本轮固定0.5混作模型改善。', '',
           'A01为已见历史共同有效152,581张/17生成器，已排除历史17张无效图。'
           'GenImage为R17固定100,000张子集去除9张DDA开发重叠后99,991张/8生成器，非官方完整评测分区。'
           '已见数据与内容交叉情况沿用R17审计，不称新盲测；本轮无新增特征提取或样本失败。'
           'DDA开发验证原头/R05的AP未有已核验记录，保持缺项，不使用外测AP替代。', '',
           f'实际训练轮次范围{int(t.epochs_executed.min())}–{int(t.epochs_executed.max())}，'
           f'选中轮次范围{int(t.selected_epoch.min())}–{int(t.selected_epoch.max())}，'
           f'总优化步数{int(t.optimizer_steps.sum())}；任务累计耗时{t.seconds.sum()/3600:.3f}小时（并行时间重叠）。'
           '每项实际loss/优化器/学习率/weight decay/batch/seed/最大及实际epoch/选中epoch/独立内容组/步骤/耗时'
           '见training_details.csv，全部逐轮loss与完整指标见epoch_training_validation_metrics.csv。', '',
           '训练loss下降但验证下降或差距扩大仅视为待分析现象，不自动证明过拟合；外测不用于选epoch或坐标。', '']
    for dataset in DATASETS:
        group='ALL' if dataset=='dda_validation' else 'MACRO'
        lines += [f'## {dataset} / {group}', '',
                  '|detector|scaler|method|'+'|'.join(rates)+'|',
                  '|---|---|---|'+'|'.join(['---:']*len(rates))+'|']
        for r in sm[(sm.dataset==dataset)&(sm.group==group)].itertuples(index=False):
            lines.append('|'+ '|'.join([r.detector,r.scaler,r.variant,*[f'{100*getattr(r,k):.3f}' for k in rates]])+'|')
        lines += ['', '|detector|scaler|new|reference|'+'|'.join('Δ'+k for k in rates)+'|',
                  '|---|---|---|---|'+'|'.join(['---:']*len(rates))+'|']
        for r in sp[(sp.dataset==dataset)&(sp.group==group)].itertuples(index=False):
            lines.append('|'+ '|'.join([r.detector,r.scaler,r.variant,r.reference,
                         *[f'{100*getattr(r,"delta_"+k):+.3f}' for k in rates]])+'|')
        lines.append('')
    regress=p[(p.variant.isin(CFG['variants']))&(p.group!='MACRO')&(p.delta_BACC<0)].copy()
    regress.to_csv(ROOT/'regressions.csv',index=False)
    lines += ['## 真图误报与假图检出权衡','',
              '所有逐生成器退化均保留在regressions.csv。ΔFPR>0表示真图误报增多；'
              'ΔTPR>0表示假图检出增加，须与ΔTNR/ΔFPR同时读。不能用总体均值替代逐鉴伪器/数据集结果。','']
    for det in CFG['detectors']:
        lines += [f'![{det} training/validation](learning_curves/{det}.png)','']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf8')
    files=[x for x in ROOT.iterdir() if x.suffix=='.csv' or x.name=='REPORT_ZH.md']+list(curves.glob('*.png'))
    dump(ROOT/'completion.json',dict(status='COMPLETE',trained_tasks=60,reference_models=60,
                                     scope=counts,metric_rows=len(m),pair_rows=len(p),
                                     files={x.relative_to(ROOT).as_posix():sha(x) for x in files}))


if __name__=='__main__':
    main()
