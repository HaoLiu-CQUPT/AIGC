from r07_common import *
from r07_metrics import MEASURES
import pandas as pd,numpy as np

def table(headers,rs):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',*['|'+'|'.join(map(str,r))+'|' for r in rs]])
def fmt(v):return f'{100*v:.2f}' if np.isfinite(v) else 'NA'

def main():
    lock();frames=[];differences=[];costs=[]
    for det in CFG['detectors']:
        p=ROOT/'external'/det;meta=json.loads((p/'summary.json').read_text());assert meta['status']=='COMPLETE';assert sha(p/'metrics.csv')==meta['metrics_sha256'] and sha(p/'paired_differences.csv')==meta['differences_sha256'];frames.append(pd.read_csv(p/'metrics.csv'));differences.append(pd.read_csv(p/'paired_differences.csv'))
        fm=json.loads((ROOT/'features'/det/'completion.json').read_text());costs.append(dict(detector=det,feature_seconds=fm['seconds'],evaluating_seconds=meta['seconds'],forwards=fm['forwards'],valid=fm['valid']))
    f=pd.concat(frames,ignore_index=True);delta=pd.concat(differences,ignore_index=True);f.to_csv(ROOT/'per_seed_generator_metrics.csv',index=False);delta.to_csv(ROOT/'paired_differences.csv',index=False)
    summary=f.groupby(['scope','detector','method','group'])[MEASURES].agg(['mean','std']);summary.columns=['_'.join(x) for x in summary.columns];summary.reset_index().to_csv(ROOT/'seed_mean_std.csv',index=False)
    ds=delta.groupby(['scope','detector','method','group','reference'])[['delta_'+k for k in MEASURES]].agg(['mean','std']);ds.columns=['_'.join(x) for x in ds.columns];ds.reset_index().to_csv(ROOT/'delta_mean_std.csv',index=False)
    macro=f[f.group=='MACRO'].groupby(['scope','detector','method'])[MEASURES].mean().reset_index();macro.to_csv(ROOT/'macro_summary.csv',index=False)
    primary=f[(f.group=='ALL')&f.seed.isin([0,CFG['primary_seed']])];primary.to_csv(ROOT/'primary_seed_ALL_metrics_confusion.csv',index=False);pd.DataFrame(costs).to_csv(ROOT/'costs.csv',index=False)
    catalog=json.loads((ROOT/'selected_checkpoint_catalog.json').read_text());details=[];history_sources=[]
    for item in catalog:
        result=json.loads(Path(item['training_result']).read_text());row={k:v for k,v in result.items() if not isinstance(v,(list,dict))};row.update(detector=item['detector'],method=item['method'],seed=item['seed'],selected_epoch=item['epoch'],training_result=item['training_result'],selection=item['selection'],R05_retrained_new_detector=item['R05_retrained_new_detector']);task=Path(item['training_result']).parent;hist=pd.read_csv(task/'history.csv');selected=hist[hist.epoch==item['epoch']].iloc[0]
        row.update({'selected_'+k:selected[k] for k in selected.index if k.startswith('train_') or k.startswith('validation_')});details.append(row);history_sources.append(dict(detector=item['detector'],method=item['method'],seed=item['seed'],history=str(task/'history.csv'),history_sha256=sha(task/'history.csv')))
    pd.DataFrame(details).to_csv(ROOT/'reused_training_details.csv',index=False);dump(ROOT/'training_history_sources.json',history_sources)
    changes=delta[~delta.group.isin(['ALL','MACRO'])].groupby(['scope','detector','method','reference','group']).delta_BACC.mean().reset_index();changes.to_csv(ROOT/'generator_BACC_differences.csv',index=False)
    common=json.loads((ROOT/'common_valid_summary.json').read_text());audit=json.loads((ROOT/'audit_summary.json').read_text());labels={'native_full':'原图原分类头','native_aligned':'同视野原图原头','R05_frozen_old_framework':'R05完整框架','single_j80':'R07单档／同流程对照','tcn12_bce':'R07 12档JPEG＋TCN'}
    lines=['# R10 GenImage六鉴伪器：冻结框架配对比较','状态：推理与服务器统计完成，独立分数复核状态以review.json为准。',f"官方8生成器评测分区100000图；所有方法共同有效{common['valid']}，处理新增排除{common['new_excluded']}。0真1假、高分判假、严格p_fake>0.5（fake logit>0；FatFormer为fake-real>0），无测试训练、校准或选模。三seed逐模型均值、非分数集成；单位%。",'DDA/NPR复用R09，UnivFD/RINE复用R07，FatFormer/C2P复用R08。旧框架前4个是历史R05冻结权重，后2个为R08中的R05结构重训。单档重训不能替代旧框架参照。',f"内容审计：{json.dumps(audit,ensure_ascii=False)}。GenImage已有J02/J03抽样，且与A01存在实际内容重叠；本表不称新盲测或独立内容验证。感知候选为保守排除，未知语义及原鉴伪器预训练重叠仍未证实。"]
    for scope in CFG['evaluation_scopes']:
        lines+=['## '+scope,'official_full为官方完整范围；dda_development_disjoint排除DDA开发精确及保守近重复候选内容组件；a01_exact_unseen_diagnostic再排除A01精确已见及J02/J03已见组件。空单元/缺少某类显示NA；MACRO按有定义单元平均，不冒充完整8生成器宏平均。',table(['鉴伪器','方法',*MEASURES],[[det,labels[method],*[fmt(r[k]) for k in MEASURES]] for det in CFG['detectors'] for method in ['native_full','R05_frozen_old_framework',*CFG['variants']] for _,r in macro[(macro.scope==scope)&(macro.detector==det)&(macro.method==method)].iterrows()])]
    lines+=['## 复核与完整结果','per_seed_generator_metrics.csv含每seed/每生成器/MACRO/ALL八项指标与整数TN/FP/FN/TP；paired_differences.csv和delta_mean_std.csv包含相对原头、R05及单档完整差值；primary_seed_ALL_metrics_confusion.csv保存主seed完整汇总。MACRO没有整数混淆矩阵。audit_coverage.csv保留各范围每生成器两类覆盖，new_processing_exclusions.jsonl保留失败，不以总均值删除逐格退化。', '## 实际训练与成本','本轮GenImage新增训练0，使用DDA侧已选定模型，未按测试表现更换seed/epoch/结构/阈值。reused_training_details.csv逐模型保存实际训练配置、图数/内容组、loss、实际/选中epoch、早停、步数、耗时、选中训练/验证完整指标及差距；training_history_sources.json指向原始逐epoch历史。所有骨干/原头/适配器冻结，仅原实验训练A/B联合模块。均为平衡BCE，辅助loss0；Adam lr0.001、wd0.01、batch64、无调度、max500/patience30。R05最低验证BCE选模，R07新流程验证0.5最高BACC，同分按更低BCE/更早epoch。', 'costs.csv列特征与评分时间；reference_summary_*.json列参考图生成/复用时间，不能混作模块训练时间。学习曲线沿用R09、R07和R08原冻结报告。', '## 历史锚点（另操作点）','A01历史R05五万训练/三seed/17生成器MACRO/dev_fpr5：UnivFD原头/旧框架BACC81.85/86.09，RINE87.60/87.93；历史完整8行表见R05_R06_R07_comparison_20261104/REPORT.md。该表使用开发FPR5%校准，不能与本GenImage固定0.5跨数据集/阈值相减归因模型改善。']
    (ROOT/'REPORT_ZH.md').write_text('\n\n'.join(lines),encoding='utf-8')
    dump(ROOT/'completion.json',dict(status='COMPUTATION_COMPLETE_REVIEW_PENDING',models=54,detectors=6,official_images=100000,common_valid=common['valid'],new_excluded=common['new_excluded'],scopes=CFG['evaluation_scopes']))
if __name__=='__main__':main()
