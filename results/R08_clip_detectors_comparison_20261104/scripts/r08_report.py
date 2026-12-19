from r07_common import *
import numpy as np,pandas as pd
from r07_metrics import MEASURES

def main():
    lock();training=[]
    for det in CFG['detectors']:
        for task in sorted((ROOT/'tasks'/det).iterdir()):
            r=json.loads((task/'result.json').read_text());s=r['selections'][r['primary_selection']];hist=pd.read_csv(task/'history.csv');row=hist[hist.epoch==s['epoch']].iloc[0]
            training.append(dict(detector=det,variant=r['variant'],seed=r['seed'],train_images=r['train_images'],validation_images=r['validation_images'],train_groups=r['train_content_groups'],validation_groups=r['validation_content_groups'],parameters=r['parameter_count'],epochs_executed=r['epochs_executed'],selected_epoch=s['epoch'],selection=r['selection'],early_stopped=r['early_stopped'],optimizer_steps=r['optimizer_steps'],seconds=r['seconds'],train_BCE=row.train_BCE,validation_BCE=row.validation_BCE,train_BACC=row.train_BACC,validation_BACC=row.validation_BACC,optimizer=r['optimizer'],lr=r['learning_rate'],weight_decay=r['weight_decay'],batch_size=r['batch_size'],max_epochs=r['max_epochs'],patience=r['patience'],scheduler=None,loss='balanced BCE only; both auxiliary coefficients0'))
    pd.DataFrame(training).to_csv(ROOT/'training_details.csv',index=False)
    text=['# R08 新增CLIP鉴伪器三方评测','', '训练与外测已完成，独立分数复核见 review.json。AIGCDetectBenchmark已见，不称新盲测。','', '0真1假，高分判假；严格p_fake>0.5，二元fake logit>0，FatFormer为logit_fake−logit_real>0。没有校准，没有测试侧选模/阈值/架构。','', '新增鉴伪器没有旧外挂权重，r05_legacy_bce为R05完整结构在新鉴伪器上按原BCE选模/早停流程重训，不冒充历史R05权重；single_j80是额外同BACC流程受控对照。两个鉴伪器全部条件共用有效样本，详细排除见coverage与exclusions文件。','']
    for scope in ['development','external']:
        frames=[pd.read_csv(ROOT/(scope+'_evaluation')/d/'metrics.csv') for d in CFG['detectors']];metrics=pd.concat(frames,ignore_index=True);metrics.to_csv(ROOT/(scope+'_per_seed_metrics.csv'),index=False)
        diffs=pd.concat([pd.read_csv(ROOT/(scope+'_evaluation')/d/'paired_differences.csv') for d in CFG['detectors']],ignore_index=True);diffs.to_csv(ROOT/(scope+'_paired_differences.csv'),index=False)
        grouped=metrics.groupby(['detector','method','group'])[MEASURES].agg(['mean','std']).fillna(0);grouped.columns=[a+'_'+b for a,b in grouped.columns];grouped.reset_index().to_csv(ROOT/(scope+'_seed_mean_std.csv'),index=False)
        dg=diffs.groupby(['detector','method','group','reference'])[['delta_'+m for m in MEASURES]].agg(['mean','std']).fillna(0);dg.columns=[a+'_'+b for a,b in dg.columns];dg.reset_index().to_csv(ROOT/(scope+'_delta_mean_std.csv'),index=False)
        text+=['## '+('DDA验证侧（参与选模，不是外测）' if scope=='development' else 'AIGCDetectBenchmark外测：17生成器MACRO'),'','单位%，三seed均值；baseline为同一冻结原头。Δ为百分点，按未四舍五入值算。','', '|鉴伪器|方法|AUC|ACC|BACC|TNR|TPR|FPR|precision|F1|ΔBACC原图|ΔBACC原R05|','|---|---|'+'---|'*10]
        means=metrics[metrics.group=='MACRO'].groupby(['detector','method'])[MEASURES].mean()
        for det in CFG['detectors']:
            for method in ['native_full','native_aligned','r05_legacy_bce','single_j80','tcn12_bce']:
                v=means.loc[det,method];a=means.loc[det,'native_full'];b=means.loc[det,'r05_legacy_bce']
                text.append('|'+det+'|'+method+'|'+'|'.join(f'{100*v[k]:.2f}' for k in MEASURES)+f'|{100*(v.BACC-a.BACC):+.2f}|{100*(v.BACC-b.BACC):+.2f}|')
        text+=['','全部指标差值、逐生成器/MACRO/ALL及各seed整数TN/FP/FN/TP见配套CSV；宏平均不定义整数混淆矩阵，seed均值不是计数。','']
        if scope=='external':
            for det in CFG['detectors']:
                mm=metrics[(metrics.detector==det)&~metrics.group.isin(['ALL','MACRO'])].groupby(['method','group']).BACC.mean()
                for ref in ['native_full','r05_legacy_bce','single_j80']:
                    delta=mm.loc['tcn12_bce']-mm.loc[ref];text.append(f'- {det} TCN vs {ref}：{int((delta>0).sum())}升/{int((delta<0).sum())}降/{int((delta==0).sum())}平；最差{delta.idxmin()} {100*delta.min():+.2f}个百分点。')
    text+=['','## 训练反馈','', 'A、B从头联合训练，官方鉴伪器全部冻结。Adam lr0.001、weight_decay0.01、batch64、无调度，max500、patience30；R05旧流程最低验证BCE选模，其余最高固定0.5验证BACC选模；没有使用校准集。逐任务实际训练图数/内容组、参数量、执行/选中epoch、步数、耗时、loss及train/validation BACC见training_details.csv，逐epoch完整loss与指标见tasks/*/*/history.csv，学习曲线见learning_curves_*.png。','', '历史UnivFD/RINE截图的R05 dev_fpr5结果回顾见 ../R07_A01_external_comparison_20261104/REVIEW_ZH_20261104.md；该历史表与本轮固定0.5分开，不跨阈值或鉴伪器计算增益。官方鉴伪器训练逐图清单不可得，完整预训练重叠独立性未证实；沿用历史审计范围与本轮已知精确文件/对齐像素重叠检查。保留全部退化，不据外测另选架构。']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for det in CFG['detectors']:
        fig,axes=plt.subplots(3,2,figsize=(13,11))
        for row,variant in enumerate(CFG['variants']):
            for seed in CFG['seeds']:
                p=ROOT/'tasks'/det/f'{variant}_seed{seed}';h=pd.read_csv(p/'history.csv');r=json.loads((p/'result.json').read_text());ep=r['selections'][r['primary_selection']]['epoch']
                for col,key in [(0,'BCE'),(1,'BACC')]:
                    ax=axes[row,col];line=ax.plot(h.epoch,h['train_'+key],alpha=.6,label=f'{seed} train')[0];ax.plot(h.epoch,h['validation_'+key],linestyle='--',color=line.get_color(),label=f'{seed} val');ax.axvline(ep,color=line.get_color(),alpha=.25);ax.set_title(variant+' '+key);ax.set_xlabel('epoch');ax.legend(fontsize=7)
        fig.suptitle(det+' frozen detector; vertical lines: selected epochs');fig.tight_layout();fig.savefig(ROOT/f'learning_curves_{det}.png',dpi=170);plt.close(fig)
    dump(ROOT/'report_completion.json',dict(status='REPORT_WRITTEN_REVIEW_PENDING',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':main()
