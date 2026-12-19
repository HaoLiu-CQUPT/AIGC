from r07_common import *
import pandas as pd,numpy as np
from r07_metrics import MEASURES
def table(headers,rs):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',*['|'+'|'.join(map(str,r))+'|' for r in rs]])
def main():
    lock();frames=[];differences=[]
    for det in CFG['detectors']:
        folder=ROOT/'external'/det;summary=json.loads((folder/'summary.json').read_text());assert summary['status']=='COMPLETE'
        assert sha(folder/'metrics.csv')==summary['metrics_sha256'] and sha(folder/'paired_differences.csv')==summary['differences_sha256']
        frames.append(pd.read_csv(folder/'metrics.csv'));differences.append(pd.read_csv(folder/'paired_differences.csv'))
    metrics=pd.concat(frames,ignore_index=True);delta=pd.concat(differences,ignore_index=True);metrics.to_csv(ROOT/'per_seed_generator_metrics.csv',index=False);delta.to_csv(ROOT/'paired_differences.csv',index=False)
    summary=metrics.groupby(['detector','method','group'])[MEASURES].agg(['mean','std']);summary.to_csv(ROOT/'seed_summary.csv')
    diffsummary=delta.groupby(['detector','method','group','reference'])[['delta_'+k for k in MEASURES]].mean();diffsummary.to_csv(ROOT/'difference_summary.csv')
    macro=metrics[metrics.group=='MACRO'].groupby(['detector','method'])[MEASURES].mean().reset_index();macro.to_csv(ROOT/'macro_summary.csv',index=False)
    primary=metrics[(metrics.group=='ALL')&metrics.seed.isin([0,CFG['primary_seed']])];primary.to_csv(ROOT/'primary_seed_ALL_confusion_metrics.csv',index=False)
    rows=[]
    for det in CFG['detectors']:
        for method in ['native_full','R05_frozen_old_framework',*CFG['variants']]:
            r=macro[(macro.detector==det)&(macro.method==method)].iloc[0];rows.append([det,method,*[f'{100*r[k]:.2f}' for k in MEASURES]])
    common=json.loads((ROOT/'common_valid_summary.json').read_text())
    lines=['# R09 DDA/NPR补充实验：A01外测三方比较','状态：外测完成。仅AIGCDetectBenchmark，已见，不是新盲测。0真1假，严格fake logit>0，即概率>0.5；未使用校准集、未重训/重选epoch/架构/阈值。',f"R07已冻结2变体×2鉴伪器×3seed，共12个模型；共同测试{common['valid']}图，新增排除{common['new_excluded']}，历史排除17。原图full原分类头baseline与固定R05五万旧框架均在相同样本、相同0.5操作点重算。",'## 17生成器MACRO，三个seed逐模型计算后平均','以下数值为%，不是模型集成；旧框架为固定历史权重，single_j80为本轮重训消融，不能替代原框架。',table(['鉴伪器','方法',*MEASURES],rows),'## 各seed/生成器/ALL完整比较','per_seed_generator_metrics.csv保留每个模型AUC/ACC/BACC/TNR/TPR/FPR/precision/F1与整数TN/FP/FN/TP；MACRO不定义整数混淆矩阵。paired_differences.csv和difference_summary.csv同时保存相对原图full、固定R05原框架和R07同流程单档的全部差值。主seed的ALL完整结果另存primary_seed_ALL_confusion_metrics.csv。','## 训练反馈与解释范围','网络、两项辅助损失及λ、联合训练/冻结参数、样本与组数、max/实际/选中epoch、早停/选模、步数、耗时和学习曲线均引用已冻结R07开发记录。此阶段是固定模型外推，不以外部成绩重选主变体；主变体仍为tcn12_bce、主seed20261014。','若出现退化，各生成器与总体均保留，不用总体均值取代逐格。12档TCN与简单拼接参数量不同，也未执行顺序打乱实验，因此性能差值不能单独证明来自顺序建模。未知压缩历史、DDA训练假图来源以SD2.1重建为主等边界仍存在。GenImage/Synthbuster尚未在此阶段评测。']
    (ROOT/'REPORT.md').write_text('\n\n'.join(lines),encoding='utf-8')
    dump(ROOT/'verification.json',dict(status='PASSED',frozen_models=12,valid=common['valid'],new_excluded=common['new_excluded'],metrics_rows=len(metrics),paired_difference_rows=len(delta),same_samples_all_methods=True,calibration_used=False,test_fitting=False,test_selection=False,source_catalog_sha256=sha(ROOT/'selected_checkpoint_catalog.json')))
    dump(ROOT/'completion.json',dict(status='COMPLETE',models=12,valid=common['valid'],new_excluded=common['new_excluded']));state('COMPLETE')
if __name__=='__main__':main()
