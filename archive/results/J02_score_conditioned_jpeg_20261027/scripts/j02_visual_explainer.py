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
for off,sig,col,label in [(-.16,'oriented_delta40',BLUE,'Q40响应'),(.16,'oriented_affine_residual40',ORANGE,'扣除线性收缩预测后的残余')]:
    rr = [pick(matches,dataset='AIGCDetectBenchmark',condition='source',detector=d,generator='ALL',signal=sig) for d in D]
    y=np.array([num(r,'paired_ordering_rate')*100 for r in rr])
    lo=np.array([num(r,'low')*100 for r in rr]); hi=np.array([num(r,'high')*100 for r in rr])
    ax.bar(x+off,y,.28,color=col,label=label,alpha=.9)
    ax.errorbar(x+off,y,yerr=[y-lo,hi-y],fmt='none',ecolor='#303640',capsize=4,lw=1.3)
    for xx,yy,hh in zip(x+off,y,hi):ax.text(xx,hh+2,f'{yy:.1f}%',ha='center',fontsize=11)
ax.axhline(50,c='#717C89',ls='--',lw=1,label='50%：无方向参照')
ax.set(ylim=(0,100),xticks=x,xticklabels=['DDA\n628对','UnivFD\n898对','RINE\n340对'],ylabel='配对排序正确率（%）',title='原图分数接近后，UnivFD、RINE仍显示响应差异')
ax.legend(loc='upper left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=10)
ax.grid(axis='y',alpha=.15)
fig.text(.075,.105,'读图：Δz > 0 表示比原图更偏向“假”；Δz < 0 表示更偏向“真”。上排阴影是图片四分位范围，不是置信区间。',fontsize=10)
fig.text(.075,.071,'下排方向在开发侧固定；误差线是95%内容组件bootstrap区间。排序率不是全测试集准确率，也不是普通AUC。',fontsize=10)
fig.text(.075,.037,'限制：配对分数只是接近；匹配后原图自身排序率仅20%—22%，存在选择效应，尚不能证明独立的生成机制。',fontsize=10,color='#8B4737')
save(fig,'01_score_conditioned_response')

# 2: native full-view fairness supplement used consistently throughout this graphic.
fig,axs=plt.subplots(2,2,figsize=(13.2,9.8),gridspec_kw={'hspace':.59,'wspace':.32})
fig.subplots_adjust(left=.075,right=.97,bottom=.17,top=.86)
fig.suptitle('实验二：加入JPEG响应，最终到底少错了多少张？',fontsize=18,y=.98)
fig.text(.5,.93,'AIGCDetectBenchmark已见固定样本：6800张，真图3400张、假图3400张；鉴伪器整体冻结',ha='center',fontsize=11)
base=[]; method=[]
for d in D:
    base.append(pick(metrics,dataset='AIGCDetectBenchmark',condition='source',detector=d,generator='ALL',method='native_full_samecal'))
    method.append(pick(metrics,dataset='AIGCDetectBenchmark',condition='source',detector=d,generator='ALL',method='LR_zx_shape'))
ax=axs[0,0]
for off,rr,col,label in [(-.17,base,GRAY,'只看原图'),(.17,method,BLUE,'原图＋JPEG响应')]:
    y=[num(r,'BACC')*100 for r in rr]
    ax.bar(x+off,y,.30,color=col,label=label)
    for xx,yy in zip(x+off,y):ax.text(xx,yy+1,f'{yy:.2f}',ha='center',fontsize=10)
ax.set(ylim=(0,104),xticks=x,xticklabels=N,ylabel='ACC＝BACC（%）',title='A. 整体判对率：两个改善，一个退化')
ax.legend(frameon=False,loc='lower right',fontsize=10);ax.grid(axis='y',alpha=.15)
ax=axs[0,1]
for j,d in enumerate(D):
    r=pick(diffs,dataset='AIGCDetectBenchmark',condition='source',detector=d,generator='ALL',metric='BACC')
    y,lo,hi=[num(r,k)*100 for k in ['point','low','high']]
    ax.errorbar(j,y,yerr=[[y-lo],[hi-y]],fmt='o',c=C[j],ms=9,capsize=6,lw=2)
    ax.annotate(f'{y:+.2f}',(j,y),xytext=(13,0),textcoords='offset points',va='center',fontsize=12)
ax.axhline(0,color='#77818F',lw=1,ls='--')
ax.set(xlim=(-.5,2.7),ylim=(-8,6),xticks=x,xticklabels=N,ylabel='BACC变化（百分点）',title='B. 相对原图的变化及95%区间');ax.grid(axis='y',alpha=.15)
ax=axs[1,0]
for j,d in enumerate(D):
    r=pick(flips,dataset='AIGCDetectBenchmark',condition='source',detector=d,generator='ALL')
    good=int(r['corrected_FN'])+int(r['corrected_FP']);bad=int(r['new_FN'])+int(r['new_FP'])
    ax.bar(j-.17,good,.30,color=BLUE,label='纠正旧错误' if j==0 else None)
    ax.bar(j+.17,bad,.30,color=ORANGE,label='引入新错误' if j==0 else None)
    ax.text(j-.17,good+9,str(good),ha='center');ax.text(j+.17,bad+9,str(bad),ha='center')
    assert good-bad==int(r['net_corrected'])
    ax.text(j,700,f'净纠正 {good-bad:+d} 张',ha='center',color=C[j],fontsize=11)
ax.set(ylim=(0,820),xticks=x,xticklabels=N,ylabel='图片数量',title='C. 有纠错，也会把原本对的图片判错')
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.02),ncol=2,fontsize=9);ax.grid(axis='y',alpha=.15)
ax=axs[1,1]
for off,k,col,label in [(-.17,'TNR',BLUE,'真图检出率变化'),(.17,'TPR',ORANGE,'假图检出率变化')]:
    y=[(num(m,k)-num(b,k))*100 for b,m in zip(base,method)]
    ax.bar(x+off,y,.30,color=col,label=label)
    for xx,yy in zip(x+off,y):ax.text(xx,yy+(.35 if yy>=0 else -.35),f'{yy:+.2f}',ha='center',va='bottom' if yy>=0 else 'top',fontsize=10)
ax.axhline(0,color='#77818F',lw=1)
ax.set(ylim=(-11,11),xticks=x,xticklabels=N,ylabel='变化（百分点）',title='D. 收益来自哪里：真图与假图分别看')
ax.legend(frameon=False,loc='upper left',fontsize=9);ax.grid(axis='y',alpha=.15)
fig.text(.075,.105,'正数表示改善。UnivFD主要抓到更多假图，但真图误报略增；RINE两端同时改善；DDA两端都退化。',fontsize=10)
fig.text(.075,.070,'阈值：各方法使用同一独立开发校准侧120张真图，按经验FPR≤5%规则确定；外部测试误报率不保证5%。',fontsize=10)
fig.text(.075,.035,'完整原图视野baseline的同校准补充为事后公平性对照；未改变方法或测试预测。区间不包含训练/校准不确定性。',fontsize=10,color='#5F6976')
save(fig,'02_detection_benefits_and_costs')

# 3: show overlap and the uncertainty of the new, small transfer subset.
fig=plt.figure(figsize=(13.2,9.1))
gs=fig.add_gridspec(2,2,height_ratios=[.65,2],left=.085,right=.96,top=.86,bottom=.22,hspace=.7,wspace=.30)
fig.suptitle('实验三：换数据、先加一次JPEG以后，收益还稳不稳？',fontsize=18,y=.98)
fig.text(.5,.928,'先检查样本重叠，再看未发现重叠的BigGAN子集；方法和阈值保持冻结',ha='center',fontsize=11)
ax=fig.add_subplot(gs[0,:])
ax.barh([0],[1400],color='#A6ADB7',height=.5,label='与已见A01重叠')
ax.barh([0],[200],left=[1400],color=BLUE,height=.5,label='未发现重叠：BigGAN')
ax.text(700,0,'1400张重叠（87.5%）',ha='center',va='center',color='white',fontsize=13)
ax.text(1500,0,'200张\n12.5%',ha='center',va='center',color='white',fontsize=11)
ax.set(xlim=(0,1600),yticks=[],xlabel='GenImage本轮抽样共1600张')
ax.set_title('样本审计：整体1600张不能当作新的独立验证',loc='left',fontsize=13)
ax.spines['left'].set_visible(False)
for j,(co,title) in enumerate([('source','A. BigGAN原始条件'),('common_J90','B. 同一批BigGAN先统一追加Q90')]):
    ax=fig.add_subplot(gs[1,j])
    for i,d in enumerate(D):
        b=pick(metrics,dataset='GenImage',condition=co,detector=d,generator='biggan_imagenet',method='native_full_samecal')
        m=pick(metrics,dataset='GenImage',condition=co,detector=d,generator='biggan_imagenet',method='LR_zx_shape')
        r=pick(diffs,dataset='GenImage',condition=co,detector=d,generator='biggan_imagenet',metric='BACC')
        y,lo,hi=[num(r,k)*100 for k in ['point','low','high']]
        assert abs(y-(num(m,'BACC')-num(b,'BACC'))*100)<1e-8
        ax.errorbar(i,y,yerr=[[y-lo],[hi-y]],fmt='o',c=C[i],ms=9,capsize=6,lw=2)
        ax.text(i,hi+1.2,f'{y:+.1f}',ha='center',color=C[i],fontsize=12)
        ax.text(i,-34,f"{num(b,'BACC')*100:.1f}%\n↓\n{num(m,'BACC')*100:.1f}%",ha='center',va='center',fontsize=10)
    ax.axhline(0,c='#77818F',ls='--',lw=1)
    ax.set(ylim=(-40,12),xticks=x,xticklabels=N,ylabel='相对原图的BACC变化（百分点）',title=title)
    ax.grid(axis='y',alpha=.15)
fig.text(.085,.145,'每个面板：100张真图＋100张假图。圆点是改善幅度；误差线是95%配对区间；下方为“原图→加入响应”的BACC。',fontsize=10)
fig.text(.085,.105,'读图：区间跨过0，意味着目前不能确认改善。UnivFD、RINE的独立子集收益都小；追加Q90后UnivFD点估计转负。',fontsize=10)
fig.text(.085,.065,'限制：未发现重叠≠保证完全独立；追加Q90只统一本轮新增处理，不能消除未知历史编码。',fontsize=10,color='#8B4737')
fig.text(.085,.025,'上述完整视野比较为同校准样本的事后公平性补充；测试方法、阈值未因这些结果重新选择。',fontsize=10,color='#5F6976')
save(fig,'03_transfer_and_encoding')

# Preserve full metrics alongside the explanatory figures.
selected=[r for r in metrics if r['method'] in ['native_full_samecal','LR_zx_shape'] and
          ((r['dataset']=='AIGCDetectBenchmark' and r['generator'] in ['ALL','MACRO']) or
           (r['dataset']=='GenImage' and r['generator'] in ['ALL','MACRO','biggan_imagenet']))]
with (OUT/'shown_scopes_full_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
cols=['dataset','condition','detector','method','generator','AUC','ACC','BACC','TNR','TPR','FPR','precision','F1','TN','FP','FN','TP']
lines=['# 图示范围的完整指标','标签0真图、1假图；高分判假，严格score>threshold。全部使用开发侧校准操作点。',
       '完整原图视野的同校准比较为事后补充。MACRO是逐生成器等权平均，混淆矩阵仅ALL/单生成器适用。',
       '|'+ '|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']
for r in selected:
    vals=[]
    for k in cols:
        v=r.get(k,'')
        vals.append(f'{float(v)*100:.2f}%' if k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1'] and v else str(v))
    lines.append('|'+'|'.join(vals)+'|')
(OUT/'FULL_METRICS.md').write_text('\n\n'.join(lines[:3])+'\n\n'+'\n'.join(lines[3:])+'\n',encoding='utf-8')
prov={'status':'COMPLETE','purpose':'visual explanation of completed J02; no new inference or selection',
      'source_sha256':{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in
       ['trajectory_distributions.csv','matched_response.csv','full_view_samecal/operating_metrics.csv',
        'full_view_samecal/paired_differences.csv','full_view_samecal/error_corrections.csv']},
      'figures':[p.name for p in sorted(OUT.glob('*.png'))], 'all_plot_values_read_from_csv':True}
(OUT/'provenance.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(prov,ensure_ascii=False))
