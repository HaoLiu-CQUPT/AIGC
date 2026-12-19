"""Presentation supplement only: expose the already computed original-head controls."""
from r04_common import *
import time

def main():
    while not (ROOT/'EXTERNAL_COMPARISON.csv').exists():time.sleep(5)
    p=pd.read_csv(ROOT/'EXTERNAL_COMPARISON.csv')
    names={'B0_raw_aligned':'原鉴伪器','Hx_LR':'原图特征LR','pre_x_concat':'原外挂框架','post_x_concat':'仅交换顺序','pre_no_x_concat':'仅去掉原图','pre_x_abs':'仅绝对差','pre_x_signed':'仅有符号差'}
    sections=['# 相对原鉴伪器的补充对照','所有值均为百分比。使用相同152,581张共同有效样本；同视野原鉴伪器B0、原图特征LR和外挂框架分别使用其冻结开发阈值，均为开发侧5%目标FPR操作点。测试FPR实际值由表中1−真图检出率得到，未在测试集重校准。']
    for group in ['ALL','MACRO']:
        sections.append('## '+('共同有效样本汇总' if group=='ALL' else '17生成器等权宏平均'))
        lines=['| 鉴伪器 | 方法 | AUC | ACC | BACC | 真图检出率 | 假图检出率 |','|---|---|---:|---:|---:|---:|---:|']
        for det in DETECTORS:
            for v,label in names.items():
                r=p[(p.detector==det)&(p.variant==v)&(p.group==group)].iloc[0]
                lines.append('| '+det+' | '+label+' | '+' | '.join(f'{100*r[m+"_mean"]:.2f}' for m in ['AUC','ACC','BACC','TNR','TPR'])+' |')
        sections.append('\n'.join(lines))
    sections.append('## 单项变化的汇总与宏平均是否一致')
    for det in DETECTORS:
        for v in list(names)[3:]:
            vals=[]
            for group in ['ALL','MACRO']:
                s=p[(p.detector==det)&(p.group==group)].set_index('variant')
                vals.append(float(s.loc[v,'BACC_mean']-s.loc['pre_x_concat','BACC_mean']))
            sections.append(f'- {det}，{names[v]}：汇总/宏平均 BACC 变化 {100*vals[0]:+.2f}/{100*vals[1]:+.2f} 个百分点。'+('两种汇总方向相反，不能概括为整体改善。' if vals[0]*vals[1]<0 else ''))
    sections.append('完整因子组合、配对区间和固定0.5概率阈值结果见 REPORT.md 及 external/ 统计表。所有排序和对比属于已见基准上的探索证据，不是新盲测；没有据此重训、调阈值或替换已部署模型。此文件是报告补充，不改变预登记计算。')
    (ROOT/'ORIGINAL_DETECTOR_COMPARISON.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print('NATIVE_REPORT_COMPLETE',flush=True)

if __name__=='__main__':main()
