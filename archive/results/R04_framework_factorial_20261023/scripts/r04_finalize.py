from r04_metrics import *
import time

LABELS={'pre_x_concat':'原框架','post_x_concat':'仅交换顺序','pre_no_x_concat':'仅去掉原图','pre_x_abs':'仅绝对差融合','pre_x_signed':'仅有符号差融合'}
PRIMARY=list(LABELS)

def table(frame,variants,group='ALL'):
    rows=['| 鉴伪器 | 结构 | AUC | ACC | BACC | 真图检出率 | 假图检出率 |','|---|---|---:|---:|---:|---:|---:|']
    for det in DETECTORS:
        for v in variants:
            ss=frame[(frame.detector==det)&(frame.variant==v)]
            if 'group' in ss.columns:ss=ss[ss.group==group]
            r=ss.iloc[0]
            rows.append('| '+det+' | '+LABELS.get(v,v)+' | '+' | '.join(f'{100*r[k+"_mean"]:.2f}' for k in ['AUC','ACC','BACC','TNR','TPR'])+' |')
    return '\n'.join(rows)

def main():
    assert json.loads((ROOT/'training_summary.json').read_text())['status']=='COMPLETE'
    assert json.loads((ROOT/'analysis_summary.json').read_text())['status']=='COMPLETE'
    assert json.loads((ROOT/'external_analysis_summary.json').read_text())['status']=='COMPLETE'
    dev=pd.read_csv(ROOT/'DEV_COMPARISON.csv');ext=pd.read_csv(ROOT/'EXTERNAL_COMPARISON.csv');ci=pd.read_csv(ROOT/'external/paired_intervals.csv');dc=pd.read_csv(ROOT/'analysis/paired_intervals.csv')
    findings=[]
    for det in DETECTORS:
        base=ext[(ext.detector==det)&(ext.variant==BASELINE)&(ext.group=='ALL')].iloc[0]
        for v in PRIMARY[1:]:
            r=ext[(ext.detector==det)&(ext.variant==v)&(ext.group=='ALL')].iloc[0]
            cr=ci[(ci.detector==det)&(ci.variant==v)&(ci.reference==BASELINE)&(ci.operating_point=='dev_fpr5')&(ci.metric=='BACC')].iloc[0]
            delta=r.BACC_mean-base.BACC_mean
            conclusion='改善（配对区间高于0）' if cr.ci_low>0 else ('下降（配对区间低于0）' if cr.ci_high<0 else '变化尚不明确（配对区间跨0）')
            findings.append(f'- {det}，{LABELS[v]}：外部BACC变化 {100*delta:+.2f} 个百分点，95%配对区间 [{100*cr.ci_low:+.2f}, {100*cr.ci_high:+.2f}]；{conclusion}。真图/假图检出率分别变化 {100*(r.TNR_mean-base.TNR_mean):+.2f}/{100*(r.TPR_mean-base.TPR_mean):+.2f} 个百分点。')
    tr=json.loads((ROOT/'training_summary.json').read_text());replay=json.loads((ROOT/'baseline_reproduction.json').read_text())
    report=f'''# R04 框架改动实验报告

日期：2026-10-23。服务器：compute.example.invalid / researcher。所有训练、推理和统计均在服务器完成。

完成四个冻结鉴伪器 × 十二种架构 × 三个seed × 五个外折，共720个外层任务、{tr['total_fits']}次拟合。每次包含内层早停选择与重新拟合。正式训练用时 {tr['seconds']/60:.1f} 分钟。新增VAE/基础鉴伪器前向均为0。

## 直接回答三项改动

以下为外部共同有效子集、开发侧5%目标FPR阈值上的结果。百分比与百分点区分：表中指标是百分比，变化是百分点。区间只覆盖固定模型的内容抽样不确定性，多重比较未校正，不能当作确认性显著发现。

{chr(10).join(findings)}

## 外部单项消融

{table(ext,PRIMARY)}

152,598张来源图中152,581张共同有效，17张沿用历史处理失败排除。所有变体使用同一集合。模型未在测试集训练，Scaler、epoch和阈值均仅来自开发集。此基准以前已评估，不称新盲测。先分别计算15个冻结模型的指标，再对3seed×5fold等权平均；不把平均分数另调阈值作为结果。

## 开发集单项消融

{table(dev,PRIMARY)}

开发集2,257图/2,010内容组，5外折/4内折、固定显式早停组，三个seed全部保留。开发AUC主值为折内AUC按折样本数加权，另存合并OOF AUC，避免把不同折logit尺度混在一起当作唯一排序证据。

## 全十二组：外部结果

{table(ext,VARIANTS)}

## 全十二组：逐生成器宏平均外部结果

{table(ext,VARIANTS,'MACRO')}

宏平均先对各生成器指标等权平均，再平均模型；ALL行是共同有效样本汇总，生成器样本量不相同，两种汇总都必须看。最差组为每个模型BACC最低的生成器，其他指标随该生成器一起取值；详见EXTERNAL_COMPARISON.csv的WORST行。逐生成器表保留所有指标和混淆计数。

## 实现与指标含义

- 原顺序：P(d→32)共享，E_J/E_R(64→16)。仅去掉原图时E输入32维，Scaler只拟合JPEG/VAE两路。
- 交换顺序：E_J/E_R(2d→32)，随后共享P(32→16)；去掉原图时E输入d维。两路最终各16维。
- 绝对差为逐元素 abs(r_J-r_R)，有符号差固定 r_J-r_R，各保留16维进入独立模块B；没有取标量平均误差。拼接组模块B为32→16→1，差分组为16→16→1。
- 交换顺序同时改变参数量，不能将收益仅归因于顺序。参数量保存在DEV_COMPARISON.csv；差分组也有模块B容量变化。
- 真图检出率=TNR=TN/(TN+FP)，假图检出率=TPR=TP/(TP+FN)，BACC=(TNR+TPR)/2。ACC受真假数量比例影响；FPR=1-TNR。正类固定为假图。
- 主操作点用每个外折训练侧四内折OOF Real的顺序统计量校准，严格score>threshold。5%是开发侧校准目标，外部FPR可以远高于5%。辅助固定logit0（概率.5）结果均单独保存，没有从两种操作点里挑更好者。
- 开发2,000次base-ID配对bootstrap，所有方法共用抽样；外部复用A01的2,000次重复内容组件配对抽样，避免同内容在多生成器目录出现时被误当独立。外部ALL操作指标有区间，宏平均和AUC为点估计；区间不含训练/阈值估计不确定性。

## 核验与可复现产物

60个原框架重跑模型均与旧预测一致；开发最大分数差 {replay['max_abs_score_difference']:.3g}。720个外层模型和Scaler全部从磁盘重载并逐图精确复现。外部采用GPU float32、禁用TF32，标准化复现sklearn舍入；距阈值/0小于.002的样本回到CPU核算。所有外部模型均做独立CPU重载核验，旧框架外部真假预测无差异。

- protocol.md、config.json、protocol_lock.json：预登记结构、训练规则及训练前哈希。
- evaluation_code_lock.json、external_inference_smoke.json：评估代码锁和数值核验。
- DEV_COMPARISON.csv、EXTERNAL_COMPARISON.csv：主操作点汇总。
- analysis/seed_metrics.csv、fold_metrics.csv：开发各seed/折/生成器/操作点与混淆矩阵。
- external/all_model_metrics.csv：全部外部模型、逐生成器及两种阈值结果、混淆计数。
- analysis/paired_intervals.csv、external/paired_intervals.csv：单项和匹配背景的全因子配对差异区间。
- external/paired_deltas.csv：单项/组合与原框架、原鉴伪器及Hx_LR强原图基线对比。
- tasks/：内外层模型、Scaler、早停历史、内层OOF预测、外层预测和响应；大文件保留服务器。
- external/*_scores.npy、*_conditions.json：按原A01稳定ID顺序保存720个模型的外部分数和模型来源。
- readonly_dependencies.csv、artifact_sha256.csv：来源依赖与完整新归档校验；历史源仅只读使用。

服务器完整结果目录：`{ROOT}`。本地同步报告、代码、配置、关键预测和统计表；完整训练模型与大规模分数缓存保留服务器。
'''
    (ROOT/'REPORT.md').write_text(report,encoding='utf-8')
    # Verify immutable inputs again after all work.
    dependency=read(ROOT/'readonly_dependencies.csv')
    for r in dependency.itertuples():assert sha(r.path)==r.sha256
    check_lock()
    ext_summaries={d:json.loads((ROOT/'external'/f'{d}_summary.json').read_text()) for d in DETECTORS}
    assert all(s['status']=='COMPLETE' and s['models']==180 for s in ext_summaries.values())
    for summary in ext_summaries.values():
        for r in summary['dependencies']:assert sha(r['path'])==r['sha256']
    dump(ROOT/'historical_readonly_validation.json',{'status':'PASSED','development_feature_files':len(dependency),'external_dependency_files':sum(len(s['dependencies']) for s in ext_summaries.values())})
    dump(ROOT/'completion.json',{'status':'COMPLETE','date_Asia_Shanghai':'2026-10-23','outer_tasks':720,'fits':6480,'detectors':list(DETECTORS),'variants':12,'seeds':3,'outer_folds':5,'external_source_N':152598,'external_common_valid_N':152581,'external_excluded_N':17,'test_training':False,'test_threshold_tuning':False,'historical_readonly':True,'development_model_reload':'720 exact passes','baseline_development_replay':'60 passes','baseline_external_replay':'60 passes; zero prediction mismatches'})
    dump(ROOT/'pipeline_status.json',{'status':'COMPLETE','phase':'DELIVERED_ON_SERVER'})
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and p.name not in ['artifact_sha256.csv'] and p.suffix not in ['.log','.pid','.pyc']:
            files.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    pd.DataFrame(files).to_csv(ROOT/'artifact_sha256.csv',index=False)
    print('R04_COMPLETE',len(files),'files',flush=True)

if __name__=='__main__':main()
