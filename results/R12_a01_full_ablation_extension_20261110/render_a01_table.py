"""Render the verified server metrics as the same grouped table used for R11."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def main():
    folder = Path(__file__).resolve().parent
    columns = [('AUC','AUC ↑'),('ACC','ACC ↑'),('BACC','BACC ↑'),('TNR','TNR ↑'),
               ('TPR','TPR ↑'),('FPR','FPR ↓'),('precision','Precision ↑'),('F1','F1 ↑')]
    groups = defaultdict(list)
    with (folder/'A01_MACRO_14methods.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            groups[row['detector']].append((row['label'], [float(row[k]) for k,_ in columns]))
    assert list(groups)==['DDA','FatFormer','C2P-CLIP'] and all(len(rows)==14 for rows in groups.values())

    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    bold = FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
    number = FontProperties(family='DejaVu Sans')
    number_bold = FontProperties(family='DejaVu Sans',weight='bold')
    blue, ink, muted, red = '#2C5B9E','#172539','#445570','#C7222B'
    fig = plt.figure(figsize=(16,18.4),dpi=170,facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100),ylim=(0,59))
    ax.axis('off')

    def put(x,y,label,size,prop=font,color=ink,align='left'):
        ax.text(x,y,label,fontsize=size,fontproperties=prop,color=color,ha=align,va='center')

    put(2.2,57.45,'AIGCDetectBenchmark 官方测试集',24,bold)
    put(2.2,56.0,'R12 受控消融  /  17 个生成器等权 MACRO  /  三 seed 指标均值（%）',12,font,muted)
    put(2.2,54.97,'152,581 张共同有效图  ·  历史排除 17 张  ·  新增排除 0 张  ·  固定 p_fake > 0.5  ·  0 真 / 1 假',11,font,muted)
    ax.add_patch(Rectangle((2.1,52.79),95.8,1.25,color='#F0F5FC',linewidth=0))
    put(2.8,53.415,'鉴伪器',11.6,bold)
    put(12.6,53.415,'方法',11.6,bold)
    xs = [36.8,45.0,53.2,61.4,69.6,77.8,86.0,94.2]
    for x,(_,header) in zip(xs,columns):
        put(x,53.415,header,11.1,number_bold,ink,'center')
    y,step = 52.79,1.12
    for name,rows in groups.items():
        best = [min(col) if key=='FPR' else max(col)
                for (key,_),col in zip(columns,zip(*(values for _,values in rows)))]
        ax.hlines(y,2.1,97.9,colors=blue,linewidth=1.4)
        put(2.8,y-step/2,name,12,number_bold)
        for i,(label,values) in enumerate(rows):
            center = y-step*(i+0.5)
            if i<2:
                ax.add_patch(Rectangle((11.7,center-step/2),86.2,step,color='#F6F8FC',linewidth=0))
            if i in (2,9,13):
                ax.hlines(center+step/2,11.7,97.9,colors='#DCE5F2',linewidth=.65)
            put(12.6,center,label,11.25,bold if i<2 else font)
            for x,value,peak in zip(xs,values,best):
                winner = abs(value-peak)<=1e-12
                put(x,center,f'{value*100:.2f}',11.7,number_bold if winner else number,
                    red if winner else ink,'center')
        y -= step*len(rows)
    ax.hlines(y,2.1,97.9,colors=blue,linewidth=1.4)
    put(2.2,4.31,'红色为组内最优值，按未四舍五入值判定。八档组的 TCN 和启用时的 Lrel 均仅使用 J75–J40。',10.4,font,muted)
    put(2.2,3.27,'各外挂均含 BCE。去 VAE 组移除逐图重建支路，沿用固定 scaler。原图原头使用单个冻结模型。',10.4,font,muted)
    put(2.2,2.23,'DDA 的 R05 为历史冻结权重。FatFormer 和 C2P-CLIP 的 R05 完整框架在对应鉴伪器上重训。',10.4,font,muted)
    put(2.2,1.19,'逐生成器、ALL 汇总的整数混淆矩阵及相对原头和 R05 的全指标配对差值另见 R12 明细。',10.4,font,muted)
    fig.savefig(folder/'AIGCDetectBenchmark_R12_14methods_MACRO.png',dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
