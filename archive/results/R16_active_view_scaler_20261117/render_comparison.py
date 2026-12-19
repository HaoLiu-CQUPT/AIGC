"""Render the frozen paired results and epoch histories for presentation."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R13 = ROOT.with_name('R13_a01_no_vae_supcon_20261110')
VARIANT = 'tcn8_no_vae_supcon'
NAMES = {'dda':'DDA','univfd':'UnivFD','rine4':'RINE','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}
COLORS = ('#4566A2', '#04847A')
TEXT = '#16273C'
MUTED = '#4C6278'
BACKGROUND = '#F5F8FC'


def appearance():
    plt.rcParams.update({'font.family': ['Microsoft YaHei','DejaVu Sans'],
                         'font.size': 13, 'text.color':TEXT, 'axes.labelcolor':MUTED,
                         'axes.unicode_minus':False, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.edgecolor':'#CBD6E5',
                         'xtick.color':MUTED, 'ytick.color':MUTED,
                         'grid.color':'#E2EAF4', 'grid.linewidth':0.85,
                         'figure.facecolor':BACKGROUND, 'savefig.facecolor':BACKGROUND})


def title(fig, main, subtitle):
    fig.text(.06,.93,main,fontsize=31,fontweight='bold')
    fig.text(.06,.865,subtitle,fontsize=15,color=MUTED)


def frame(root, det, seed):
    task = root/'tasks'/det/f'{VARIANT}_seed{seed}'
    result = json.loads((task/'result.json').read_text(encoding='utf-8'))
    history = pd.read_csv(task/'history.csv')
    assert len(history)==result['epochs_executed']
    selected = result['selections']['bacc']['epoch']
    return history, selected


def learning_curves(old_root, new_root, output, seed=20261015):
    data = [(det, [frame(root,det,seed) for root in (old_root,new_root)]) for det in NAMES]
    fig, axes = plt.subplots(2,3,figsize=(17,9))
    fig.subplots_adjust(left=.065,right=.965,top=.755,bottom=.12,wspace=.35,hspace=.68)
    title(fig, '同一训练配置下的 BCE 学习曲线',
          f'八档差分 TCN 去 VAE + Lsup  ·  DDA 训练 50,000 张 / 验证 5,000 张  ·  种子 {seed}')
    for ax, (det, histories) in zip(axes.flat,data):
        annotations = []
        for i, (h, chosen) in enumerate(histories):
            color = COLORS[i]
            val = h[h.epoch==chosen].iloc[0].validation_BCE
            minimum = h.loc[h.validation_BCE.idxmin()]
            ax.plot(h.epoch,h.train_BCE,color=color,alpha=.68,linewidth=1.25)
            ax.plot(h.epoch,h.validation_BCE,color=color,linestyle='--',linewidth=1.5)
            ax.scatter(chosen,val,c=color,marker='D',edgecolor='white',linewidth=.6,s=55,zorder=4)
            ax.scatter(minimum.epoch,minimum.validation_BCE,s=88,facecolors='none',
                       edgecolors=color,linewidths=1.3,zorder=5)
            ax.axvline(len(h),color=color,linestyle=':',linewidth=1.15)
            annotations.append(f'{chosen} / {int(minimum.epoch)} / {len(h)}')
        ax.text(0,1.20,NAMES[det],transform=ax.transAxes,fontsize=18,fontweight='bold')
        ax.text(0,1.06,f'旧 {annotations[0]}     新 {annotations[1]}',transform=ax.transAxes,
                fontsize=12,color=MUTED)
        ax.grid(axis='y')
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel('训练轮次')
        ax.set_ylabel('BCE')
    key = axes.flat[-1]
    key.set_axis_off()
    handles = [
        Line2D([],[],color=COLORS[0],lw=3,label='R13 scaler · 原图、J80、R21'),
        Line2D([],[],color=COLORS[1],lw=3,label='新 scaler · 原图、J75 至 J40'),
        Line2D([],[],color=MUTED,label='训练 BCE'),
        Line2D([],[],color=MUTED,linestyle='--',label='DDA 验证 BCE'),
        Line2D([],[],color=MUTED,marker='D',linestyle='None',label='按验证 BACC 选中轮'),
        Line2D([],[],color=MUTED,marker='o',markerfacecolor='none',linestyle='None',label='验证 BCE 最低轮'),
        Line2D([],[],color=MUTED,linestyle=':',label='实际训练结束'),
    ]
    key.legend(handles=handles,loc='center left',frameon=False,fontsize=13,labelspacing=.9)
    fig.text(.06,.045,'各子图独立纵轴  ·  子标题依次为选中轮 / 最低验证 BCE 轮 / 实际训练轮数',color=MUTED)
    fig.savefig(output,dpi=200)
    plt.close(fig)


def bacc_comparison(root, output):
    scores = pd.read_csv(root/'per_seed_generator_metrics.csv')
    pairs = pd.read_csv(root/'paired_differences.csv')
    p = pairs[(pairs.reference==VARIANT)&(pairs.group=='MACRO')]
    s = scores[(scores.group=='MACRO')&scores.method.isin([VARIANT,'refit_active_scaler'])]
    fig, axes = plt.subplots(1,2,figsize=(16,8.5),sharex=True)
    fig.subplots_adjust(left=.14,right=.96,top=.75,bottom=.23,wspace=.6)
    title(fig,'用原图和八档 JPEG 重拟合 scaler 后的外测 BACC',
          '相对 R13 当前版的同样本配对差值  ·  固定判假阈值 p_fake > 0.5')
    span = 100*p.delta_BACC.abs().max()
    span = max(.05,span)*1.22
    for ax,(dataset,name) in zip(axes, [('a01','AIGCDetectBenchmark'),('genimage','GenImage')]):
        panel = p[p.dataset==dataset]
        result = s[s.dataset==dataset].groupby('method').BACC.mean()
        assert len(panel)==15 and len(result)==2
        ax.set_title(name + f'   {100*result[VARIANT]:.2f}% → {100*result["refit_active_scaler"]:.2f}%',
                     loc='left',fontsize=19,pad=20,fontweight='bold')
        ax.axvline(0,color='#7B8BA1',lw=1.05,zorder=0)
        ax.set_xlim(-span,span)
        ax.set_yticks(range(5),labels=NAMES.values())
        ax.invert_yaxis()
        for i,det in enumerate(NAMES):
            d = 100*panel.loc[panel.detector==det].sort_values('seed').delta_BACC.to_numpy()
            assert len(d)==3
            mean = np.mean(d)
            ax.plot([d.min(),d.max()],[i,i],color='#A8B9CD',lw=2,solid_capstyle='round')
            ax.scatter(d,i+np.array([-.13,0,.13]),s=34,c='#718CB3',alpha=.78,zorder=2)
            ax.scatter(mean,i,s=68,marker='D',c=COLORS[1],edgecolor='white',linewidth=.75,zorder=3)
        ax.grid(axis='x')
        ax.set_xlabel('新 scaler − R13 的 BACC（百分点）')
        ax.yaxis.set_tick_params(length=0)
    fig.text(.14,.115,'圆点是三个配对种子，菱形是种子均值。标题中的 BACC 对生成器、种子和鉴伪器等权平均。',
             color=MUTED, fontsize=14)
    fig.savefig(output,dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    appearance()
    assert json.loads((ROOT/'completion.json').read_text(encoding='utf-8'))['status']=='COMPLETE'
    learning_curves(R13,ROOT,ROOT/'learning_curves_scaler_pair.png')
    bacc_comparison(ROOT,ROOT/'external_bacc_scaler_pair.png')
