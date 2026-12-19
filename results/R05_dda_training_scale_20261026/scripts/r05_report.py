from r05_common import *
from r05_metrics import MEASURES
import numpy as np,pandas as pd
def main():
    check_lock();allrows=[];training=[]
    for det in CONFIG['detectors']:
        assert json.loads((ROOT/'external'/det/'summary.json').read_text())['status']=='COMPLETE'
        frame=pd.read_csv(ROOT/'external'/det/'model_metrics.csv',dtype={'size':str});allrows.append(frame)
        for p in sorted((ROOT/'tasks'/det).glob('*/result.json')):training.append(json.loads(p.read_text()))
    df=pd.concat(allrows,ignore_index=True);df.to_csv(ROOT/'per_model_generator_metrics.csv',index=False)
    keys=['detector','size','method','operating_point','group'];counts=['N','real_n','fake_n','TN','FP','FN','TP']
    # Mean per-model metrics and counts are labeled; integer per-seed matrices remain in df.
    summary=df.groupby(keys,dropna=False)[MEASURES+counts].mean().reset_index()
    std=df.groupby(keys,dropna=False)[MEASURES].std(ddof=0).reset_index().rename(columns={m:m+'_seed_std' for m in MEASURES})
    summary=summary.merge(std,on=keys)
    macros=[]
    for values,g in summary[summary.group!='ALL'].groupby(keys[:-1]):
        macros.append(dict(zip(keys[:-1],values),group='MACRO',**{m:float(g[m].mean()) for m in MEASURES}))
    summary=pd.concat([summary,pd.DataFrame(macros)],ignore_index=True);summary.to_csv(ROOT/'summary_metrics.csv',index=False)
    # True seed-level macro SD, rather than averaging per-generator SD.
    sd=df[df.group!='ALL'].groupby(keys[:-1]+['seed'])[MEASURES].mean().reset_index().groupby(keys[:-1])[MEASURES].std(ddof=0).reset_index()
    sd.to_csv(ROOT/'macro_seed_std.csv',index=False)
    differences=[]
    for row in summary[summary.method=='full_response'].to_dict('records'):
        for baseline in ['original_head_full','original_head_aligned']:
            b=summary[(summary.detector==row['detector'])&(summary.method==baseline)&(summary.operating_point==row['operating_point'])&(summary.group==row['group'])].iloc[0]
            differences.append({k:row[k] for k in keys}|{'baseline':baseline}|{m+'_delta':row[m]-float(b[m]) for m in MEASURES})
    pd.DataFrame(differences).to_csv(ROOT/'paired_differences.csv',index=False)
    fields=['detector','size','seed','train_images','validation_images','calibration_images','train_content_groups','parameter_count','max_epochs','epochs_executed','selected_epoch','optimizer_steps','seconds','best_validation_BCE','threshold','calibration_real_N','calibration_FP']
    pd.DataFrame([{k:r.get(k) for k in fields} for r in training]).to_csv(ROOT/'training_details.csv',index=False)
    audit=json.loads((ROOT/'audit_summary.json').read_text());valid=json.loads((ROOT/'common_valid_summary.json').read_text())
    report=['# R05 DDA 扩量训练与 AIGCDetectBenchmark 重跑','',
      '状态：COMPLETE。鉴伪器整体冻结，模块A/B从头联合训练。测试已见，不是新盲测；全部规模/seed均报告，没有按外部指标挑epoch或规模。5万张为预定主规模、1万张为数量对照；没有执行2千或全量档。',
      '',f"来源目录共{audit['inventory_images']}张；审计候选{audit['source_images']}张，选定进入特征提取{audit['eligible_images']}张；跨鉴伪器共同有效{valid['valid_images']}张DDA图。外部共同152,581张，17条历史失败保留排除。",
      '', '损失：类别平衡BCEWithLogits；Adam lr=.001, weight_decay=.01, batch64，max500，patience30；最低DDA验证加权BCE选checkpoint，不将验证/校准并回训练。实际轮次与训练图数见training_details.csv；逐epoch曲线/指标在tasks/*/*/history.csv。',
      '', '0真1假；fake logit越高越假，严格score>threshold。dev_fpr5来自本轮独立DDA校准Real目标经验FPR≤5%，不保证外部5%；default_0为sigmoid .5。BACC=(TNR+TPR)/2。MACRO按17生成器等权，ALL按样本汇总；先算seed指标再平均，不是集成。',
      '', '本轮开发来源/划分/阈值与旧2,257图协议不同，不能将旧表与新表的差值全部归因于数量。数量效应用本轮同来源嵌套子集比较。完整原生视野原头为主baseline，另列与截图相同布局的同视野原头对照。',
      '', '所有数值表单位为百分数。完整指标、各seed整数混淆矩阵、逐生成器覆盖及差值见CSV；汇总平均混淆计数不冒充单模型整数矩阵。']
    for size in json.loads((ROOT/'training_subsets.json').read_text()):
        for baseline,title in [('original_head_full','原生完整视野原头'),('original_head_aligned','同视野原头（对应截图布局）')]:
            for op in ['dev_fpr5','default_0']:
                report+=['',f'## 训练目标 {size} / {title} / {op} / MACRO','', '|鉴伪器|方法|AUC|ACC|BACC|TNR|TPR|FPR|precision|F1|','|---|---|---|---|---|---|---|---|---|---|']
                for det in CONFIG['detectors']:
                    for method,name in [(baseline,'原分类头'),('full_response','完整响应')]:
                        q=summary[(summary.detector==det)&(summary.method==method)&(summary.operating_point==op)&(summary.group=='MACRO')]
                        if method=='full_response':q=q[q['size']==size]
                        r=q.iloc[0];report.append('|'+ '|'.join([det,name,*[f'{100*r[m]:.2f}' for m in MEASURES]])+'|')
    report+=['','## 解释范围','','不能预设扩量有效：DDA训练假图主要为SD2.1重建，域偏移和生成器覆盖仍有限。下降与失败完整保留。AIGCDetectBenchmark诊断快照见external/*/epoch_diagnostics.csv，不参与主checkpoint选择。GenImage/Synthbuster不在本轮重跑范围内，需后续独立审计。']
    (ROOT/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    # Four figures cover all scale/seed curves, without selecting a favorable task.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for det in CONFIG['detectors']:
        fig,axes=plt.subplots(2,2,figsize=(12,8));sizes=list(json.loads((ROOT/'training_subsets.json').read_text()))
        for ax,size in zip(axes.flat,sizes):
            for seed in CONFIG['seeds']:
                h=pd.read_csv(ROOT/'tasks'/det/f'{size}_seed{seed}'/'history.csv')
                ax.plot(h.epoch,h.train_normalized_weighted_BCE,alpha=.7,label=f'{seed} train')
                ax.plot(h.epoch,h.validation_normalized_weighted_BCE,'--',alpha=.7,label=f'{seed} val')
            ax.set_title(f'{det}: target {size}');ax.set_xlabel('Epoch');ax.set_ylabel('Normalized weighted BCE');ax.legend(fontsize=6)
        fig.tight_layout();fig.savefig(ROOT/f'learning_curves_{det}.png',dpi=150);plt.close(fig)
    state('COMPLETE',report=str(ROOT/'REPORT.md'),training_tasks=len(training))
    dump(ROOT/'completion.json',dict(status='COMPLETE',training_tasks=len(training),updated_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':main()
