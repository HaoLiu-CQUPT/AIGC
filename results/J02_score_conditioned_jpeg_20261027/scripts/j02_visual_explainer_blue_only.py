"""Render existing, verified J02 tables on the server; no new model/test selection."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path('/srv/aigc/DDA_data/eval/results/J02_score_conditioned_jpeg_20261027')
OUT = ROOT / 'visual_explanation_20261101'
OUT.mkdir(exist_ok=True)
for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc']:
    if Path(p).exists():
        font_manager.fontManager.addfont(p)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=p).get_name()
        break
plt.rcParams.update({'font.size': 11, 'axes.unicode_minus': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.titleweight': 'bold'})
D = ['dda', 'univfd', 'rine4']
N = ['DDA', 'UnivFD', 'RINE']
C = ['#B44B35', '#247D9A', '#5C669B']
BLUE, ORANGE, GRAY = '#2864A4', '#CC613C', '#8794A4'
def read(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def pick(rows, **kv):
    r = [r for r in rows if all(str(r.get(k)) == str(v) for k,v in kv.items())]
    assert len(r) == 1, (kv, len(r))
    return r[0]
def num(r,k): return float(r[k])
def save(fig, name):
    fig.savefig(OUT / (name+'.png'), dpi=150, facecolor='white')
    fig.savefig(OUT / (name+'.svg'), facecolor='white')
    plt.close(fig)
curves = read('trajectory_distributions.csv')
matches = read('matched_response.csv')
metrics = [r for r in read('full_view_samecal/operating_metrics.csv') if r['operating_point']=='same_development_calibration_fpr5']
diffs = read('full_view_samecal/paired_differences.csv')
flips = [r for r in read('full_view_samecal/error_corrections.csv') if r['operating_point']=='same_development_calibration_fpr5']

# 1: show the raw observation separately from the score-conditioned diagnostic.
fig = plt.figure(figsize=(13.2, 9.6))
gs = fig.add_gridspec(2, 3, left=.075, right=.975, bottom=.19, top=.87, hspace=.65, wspace=.3)
fig.suptitle('实验一：曲线分开以后，还要排查“原图分数不同”的影响', fontsize=18, y=.98)
fig.text(.5,.929,'上排：全体样本的现象　　下排：只比较原图分数相近的真假配对',ha='center',color='#45505F')
for j,(de,nn) in enumerate(zip(D,N)):
    ax = fig.add_subplot(gs[0,j])
    for lab,col,labname in [('0',BLUE,'真图'),('1',ORANGE,'假图')]:
        rr = [pick(curves,dataset='AIGCDetectBenchmark',condition='source',detector=de,q=q,label=lab) for q in [95,90,80,60,40]]
        med = [0]+[num(r,'median') for r in rr]
        lo = [0]+[num(r,'p25') for r in rr]
        hi = [0]+[num(r,'p75') for r in rr]
        ax.plot(range(6),med,'o-',color=col,label=labname,lw=2)
        ax.fill_between(range(6),lo,hi,color=col,alpha=.15)
    ax.axhline(0,color='#808080',lw=.8,ls=':')
    ax.set(title=nn,xticks=range(6),xticklabels=['原图','95','90','80','60','40'],xlabel='JPEG质量 → 越往右压缩越强',ylabel='Δz：相对原图的判假分数变化')
    ax.grid(axis='y',alpha=.18)
    if j==0: ax.legend(loc='lower left',frameon=False,ncol=2,fontsize=10)
ax = fig.add_subplot(gs[1,:])
x = np.arange(3)
for off,sig,col,label in [(0.,'oriented_delta40',BLUE,'Q40响应')]:
    rr = [pick(matches,dataset='AIGCDetectBenchmark',condition='source',detector=d,generator='ALL',signal=sig) for d in D]
    y=np.array([num(r,'paired_ordering_rate')*100 for r in rr])
    lo=np.array([num(r,'low')*100 for r in rr]); hi=np.array([num(r,'high')*100 for r in rr])
    ax.bar(x+off,y,.40,color=col,label=label,alpha=.9)
    ax.errorbar(x+off,y,yerr=[y-lo,hi-y],fmt='none',ecolor='#303640',capsize=4,lw=1.3)
    for xx,yy,hh in zip(x+off,y,hi):ax.text(xx,hh+2,f'{yy:.1f}%',ha='center',fontsize=11)
ax.axhline(50,c='#717C89',ls='--',lw=1,label='50%：无方向参照')
ax.set(ylim=(0,100),xticks=x,xticklabels=['DDA\n628对','UnivFD\n898对','RINE\n340对'],ylabel='配对排序正确率（%）',title='原图分数接近后，UnivFD、RINE仍显示响应差异')
ax.legend(loc='upper left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=10)
ax.grid(axis='y',alpha=.15)
fig.text(.075,.105,'读图：Δz > 0 表示比原图更偏向“假”；Δz < 0 表示更偏向“真”。上排阴影是图片四分位范围，不是置信区间。',fontsize=10)
fig.text(.075,.071,'下排方向在开发侧固定；误差线是95%内容组件bootstrap区间。排序率不是全测试集准确率，也不是普通AUC。',fontsize=10)
fig.text(.075,.037,'限制：配对分数只是接近；匹配后原图自身排序率仅20%—22%，存在选择效应，尚不能证明独立的生成机制。',fontsize=10,color='#8B4737')
save(fig,'01_score_conditioned_response_blue_only')

