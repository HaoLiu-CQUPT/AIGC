"""Render the locally verified results from the six frozen external evaluations."""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT/'reports'
FIXED = 'crossing_fixed_train'
ADAPTIVE = 'crossing_adaptive_test'
METHODS = {'native_full':'原图原分类头（Baseline）', 'R05_full_framework':'R05 完整框架',
           'fixed':'R21 固定八档','feature_first':'R21 先提特征再选八档',
           ADAPTIVE:'R29 自适应八档（二分选档）', FIXED:'R29 固定使用训练八档'}
DATASETS = {'a01':'AIGCDetectBenchmark','genimage':'GenImage','aiginow':'AIGI-Now',
            'aigibench':'AIGIBench','synthbuster':'Synthbuster','chameleon':'Chameleon'}
DETECTORS = {'dda':'DDA','univfd':'UnivFD','rine4':'RINE','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}


def render():
    df = pd.read_csv(REPORTS/'overall.csv').set_index('method').loc[list(METHODS)] * 100
    fields = ['ACC','AP','BACC','AUC']
    datasets = pd.read_csv(REPORTS/'dataset_metrics.csv').pivot(index='dataset',columns='method',values='BACC')*100
    detectors = pd.read_csv(REPORTS/'detector_metrics.csv').pivot(index='detector',columns='method',values='BACC')*100
    display = pd.DataFrame({'方法':list(METHODS.values())})
    for field in fields:
        display[field] = df[field].values
    rows = [['方法',*fields],*[[r[0],*(f'{n:.2f}' for n in r[1:])] for r in display.itertuples(index=False,name=None)]]
    width, height = 1800, 700
    img = Image.new('RGB',(width,height),'white')
    draw = ImageDraw.Draw(img)
    fonts = Path('C:/Windows/Fonts')
    def label(x,y,value,size,bold=False,color='#142c43',anchor='lm'):
        font = ImageFont.truetype(str(fonts/('msyhbd.ttc' if bold else 'msyh.ttc')),size)
        draw.text((x,y),value,font=font,fill=color,anchor=anchor)
    label(38,56,'R29 测试沿用训练八档',54,True)
    label(38,125,'六个数据集 × 五个鉴伪器，30 个组合等权平均',30,color='#51697d')
    for i,row in enumerate(rows):
        top=171+i*63
        draw.rectangle((36,top,width-36,top+62), fill=('#dce8f5' if i==0 else '#e7eff9' if i%2==0 else '#f7f9fc'))
        label(58,top+31,row[0],31,i in (0,len(rows)-1))
        for j,x in enumerate((827,1093,1352,1610)):
            best = i>0 and df.iloc[i-1][fields[j]]==df[fields[j]].max()
            label(x,top+31,row[j+1]+(' ↑' if i==0 else ''),33,best or i==0,'#b72028' if best else '#142c43','mm')
    label(38,655,'单位为 %。红色为列最高值。R29 两行使用相同权重。',29,color='#51697d')
    img.save(REPORTS/'six_dataset_comparison.png',optimize=True)
    lines=['# R29 测试沿用训练八档','','对照使用同一批冻结权重和样本，严格 p_fake > 0.5 判假。','',
           '| 数据集 | 固定训练八档 BACC | 逐图八档 BACC | 固定减逐图（百分点） |',
           '|---|---:|---:|---:|']
    for key,name in DATASETS.items():
        row = datasets.loc[key]
        lines.append(f'| {name} | {row[FIXED]:.2f} | {row[ADAPTIVE]:.2f} | {row[FIXED]-row[ADAPTIVE]:+.2f} |')
    lines += ['','| 鉴伪器 | 原图 BACC | 固定训练八档 BACC | 相对原图（百分点） | 相对逐图（百分点） |',
              '|---|---:|---:|---:|---:|']
    for key,name in DETECTORS.items():
        row = detectors.loc[key]
        lines.append(f"| {name} | {row.native_full:.2f} | {row[FIXED]:.2f} | {row[FIXED]-row.native_full:+.2f} | {row[FIXED]-row[ADAPTIVE]:+.2f} |")
    lines+=['','Synthbuster 使用共享真图池按九个生成器作宏平均。Chameleon 为全部配对样本汇总，其他数据集按生成器或官方组等权。','',
            '完整 ACC、AP、BACC、AUC、TNR、TPR、FPR、precision 和 F1 见 overall.csv。逐样本分组计数、混淆矩阵及种子级配对差值见 per_seed_group_metrics.csv 和 per_seed_group_deltas.csv。']
    (REPORTS/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    render()
