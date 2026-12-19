"""Independent cross-check plus presentation of results. No model fitting."""
from pathlib import Path
import json, hashlib, html
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager

p = Path(__file__).resolve().parents[1]
def read(n):
    return pd.read_csv(p/(n+'.csv'))
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

names = {'dda':'DDA','univfd':'UnivFD','rine4':'RINE','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}
qs = [0,*range(95,39,-5)]
m = read('metrics_mean').set_index(['detector','method'])
seed = read('metrics_per_seed').set_index(['detector','method','seed'])
tr = read('trends').set_index(['detector','scale','effect','q','label']).sort_index()
delta = read('deltas_mean').set_index(['detector','method','reference'])
pair = read('paired_fake_minus_real').set_index(['detector','scale','effect','q'])
assert len(m)==145 and len(seed)==155 and len(tr)==1820
assert len(delta)==435 and len(pair)==910
old='R05_full_framework'
rates = ['AUC','ACC','BACC','TNR','TPR','FPR','AP','precision','F1']
counts = ['TN','FP','FN','TP']
fields = rates+counts
def check(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-9)
def score(d,k,s,y,z):
    row = seed.loc[(d,k,s)]
    tn,fp,fn,tp = confusion_matrix(y,z>0,labels=[0,1]).ravel()
    assert (tn+fp,fn+tp)==(2500,2500)
    check(row[counts].values,[tn,fp,fn,tp])
    check(row[['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']].values,
        [roc_auc_score(y,z),(tn+tp)/5000,(tn+tp)/5000,tn/2500,tp/2500,fp/2500,
         tp/max(1,tp+fp),2*tp/(2*tp+fn+fp)])
records = []
def ci(v):
    a=v.mean()
    h=1.96*v.std(ddof=1)/np.sqrt(len(v))
    return a,a-h,a+h
def add(d,label,contrast,q,v):
    mean,lo,hi=ci(v)
    records.append(dict(detector=d,label=label,contrast=contrast,q=q,N=len(v),
        mean_pp=mean,lo_pp=lo,hi_pp=hi,median_pp=np.median(v),up_pct=100*np.mean(v>0),down_pct=100*np.mean(v<0)))
keys = None
for d in names:
    path=p/(d+'.npz')
    receipt=json.loads((p/(d+'.json')).read_text())
    assert receipt['excluded']==0 and receipt['unchanged'] and receipt['sha256']==digest(path)
    a=np.load(path)
    y=a['y']
    ids=sorted(zip(a['id'],a['group'],y))
    if keys is None: keys=ids
    assert keys==ids and len(set(a['id']))==5000
    assert a['q'].tolist()==qs
    r,b = [a[k].astype('float64') for k in ('raw','blur')]
    score(d,'native_full',0,y,a['native'])
    score(d,'native_aligned',0,y,r[:,0])
    for s,z in zip(a['seeds'],a['old']):
        score(d,old,s,y,z)
    for k,row in m.loc[d].iterrows():
        check(row.values,seed.loc[d].loc[k].mean(axis=0).values)
        for ref in ('native_full','native_aligned',old):
            check(delta.loc[(d,k,ref)].values,(row-m.loc[(d,ref)]).values)
    for j,q in enumerate(qs):
        score(d,'raw_'+str(q),0,y,r[:,j])
        score(d,'blur_'+str(q),0,y,b[:,j])
        for label in (0,1):
            mask=y==label
            x,g=r[mask],b[mask]
            for effect,z in [('direct',x),('after_blur',g)]:
                check(tr.loc[(d,'logit',effect,q,label),'median'],np.median(z[:,j]-z[:,0]))
                check(tr.loc[(d,'p_fake',effect,q,label),'mean'],np.mean(expit(z[:,j])-expit(z[:,0])))
            x,g=100*expit(x),100*expit(g)
            add(d,label,'filtered_minus_raw_at_same_Q',q,g[:,j]-x[:,j])
            add(d,label,'filtered_jpeg_minus_filtered',q,g[:,j]-g[:,0])
            add(d,label,'direct_jpeg_minus_raw',q,x[:,j]-x[:,0])
            add(d,label,'change_in_jpeg_response',q,(g[:,j]-g[:,0])-(x[:,j]-x[:,0]))
            if j==len(qs)-1:
                add(d,label,'filtered_Q40_minus_filtered_Q95',q,g[:,j]-g[:,1])
                add(d,label,'direct_Q40_minus_direct_Q95',q,x[:,j]-x[:,1])
pd.DataFrame(records).to_csv(p/'probability_contrasts.csv',index=False)
print('Verified 155 metric rows, sample alignment, reference deltas and all response curves',flush=True)

def number(d,e,l,q,scale='p_fake'):
    return tr.loc[(d,scale,e,q,l),'mean' if scale=='p_fake' else 'median']*(100 if scale=='p_fake' else 1)
def pct(x):
    return f'{100*x:.2f}'
def signed(x):
    return f'{x:+.2f}' if abs(x)>=.005 else '0.00'
def fmt(row,diff=False):
    return [(signed if diff else lambda x:f'{x:.2f}')(row[f]*100) for f in rates]+[f'{row[f]:+.2f}' if diff else f'{row[f]:.2f}'.removesuffix('.00') for f in counts]
def table(cols,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def label(k):
    if k=='native_full':return '原图原头'
    if k==old:return 'R05 三种子均值'
    a,q=k.split('_')
    return ('高斯' if a=='blur' else '对齐原图')+(' + Q'+q if q!='0' else '')

def probability_plot():
    font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'text.color':'#142c47',
                         'axes.labelcolor':'#38526a','xtick.color':'#486177','ytick.color':'#486177','font.size':11})
    fig,axes=plt.subplots(2,3,figsize=(16,8.8))
    fig.subplots_adjust(top=.80,bottom=.105,left=.055,right=.98,hspace=.47,wspace=.18)
    fig.text(.055,.932,'高斯滤波后再压缩，真图与假图的平均判假概率',fontsize=23,weight='bold')
    fig.text(.055,.88,'DDA  ·  COCO-SD-2 验证集     /     真图 2,500 张，SD2.1 假图 2,500 张     /     7×7 高斯核，σ = 1 像素',fontsize=13,color='#436078')
    colors=['#00776f','#cd4527']
    for ax,(d,title) in zip(axes.flat,names.items()):
        ax.set_title(title,loc='left',fontsize=16,weight='bold',pad=10)
        for l,c in enumerate(colors):
            for effect in ['raw_score','blur_score']:
                bl=effect=='blur_score'
                vals=[number(d,effect,l,q) for q in qs]
                ax.plot(range(13),vals,ls='-' if bl else '--',lw=2.4 if bl else 1.6,
                        color=c,marker='o' if bl else None,ms=4,alpha=1 if bl else .72)
        ax.set_xlim(-.2,12.25)
        ax.set_ylim(-2,102)
        ax.set_yticks(range(0,101,25),[f'{x}%' for x in range(0,101,25)])
        ax.set_xticks([0,1,4,6,8,10,12],['起点','95','80','70','60','50','40'])
        ax.grid(axis='y',color='#dce6ee')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
        for s in ax.spines.values():s.set_visible(False)
    legend=axes.flat[-1]
    legend.axis('off')
    legend.text(.04,.96,'读图说明',fontsize=16,weight='bold',transform=legend.transAxes)
    for i,(c,text) in enumerate(zip(colors,['真图','假图'])):
        for j,arm in enumerate(['先滤波再压缩','直接压缩']):
            y=.77-.14*(i*2+j)
            legend.plot([.04,.18],[y,y],color=c,ls='--' if j else '-',lw=2.5,transform=legend.transAxes)
            legend.text(.22,y,text+'  ·  '+arm,va='center',fontsize=13,transform=legend.transAxes)
    legend.text(.04,.04,'实线起点为仅滤波，虚线起点为对齐原图。\n各档均从起点独立编码。',fontsize=12,linespacing=1.6,transform=legend.transAxes)
    fig.text(.055,.027,'横轴为 JPEG 质量，向右压缩增强。纵轴为平均判假概率，越高表示越倾向于判假。',color='#436078',fontsize=12)
    fig.savefig(p/'probability.png',dpi=165)
    plt.close(fig)

probability_plot()
doc=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>高斯滤波与 JPEG 压缩｜DDA 验证集</title>
<style>
body{margin:0 auto;padding:32px 3vw 90px;max-width:1420px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#162d46;background:#f7f9fb}
h1,h2{line-height:1.3}h1{font-size:30px}h2{font-size:22px;margin-top:36px}p{max-width:1060px}a{color:#00695e}img{display:block;width:100%;margin:18px 0}
section,details{margin:12px 0;padding:18px 20px;background:white;border:1px solid #e0e6ed;border-radius:9px}
summary{cursor:pointer;font-weight:bold}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%;white-space:nowrap}
th,td{padding:7px 10px;border-bottom:1px solid #e6ecf0;text-align:right}th{background:#e8eff5}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#f0f5fa;font-weight:bold}
tr:hover{background:#effbf6}.scroll{overflow:auto}small{font-size:14px;color:#49677e}nav{color:#396176;font-weight:bold}
</style><nav>J05　 /　DDA 开发验证　 /　2026-12-17</nav>
<h1>先高斯滤波，再做不同强度的 JPEG 压缩</h1>
<p>同一批 2,500 对真图和 SD2.1 假图，五个完整鉴伪器均冻结。两条路径各自保留未压缩的起点，独立编码 Q95 至 Q40 共 12 档。所有模型均通过抽样回放，逐图 ID 和内容组一致，本轮排除 0 张。仅限 DDA 的 COCO-SD-2 验证集和这一种滤波强度。</p>
<img src="probability.png" alt="各鉴伪器的平均判假概率">
<h2>滤波和压缩分别改变了多少</h2>
<p>下表逐图计算后取均值。前三列概率为百分比。变化量为百分点，正值表示更倾向于判假。最后两列分别以仅滤波、对齐原图为起点。</p>''']
rows=[]
for d in names:
    for l in [0,1]:
        def v(e,q):return number(d,e,l,q)
        rows.append([names[d],['真图','假图'][l],f"{v('raw_score',0):.2f}",f"{v('blur_score',0):.2f}",f"{v('blur_score',40):.2f}",
                     signed(v('blur_at_q',0)),signed(v('after_blur',40)),signed(v('direct',40))])
doc.append(table(['鉴伪器','类别','原图','仅滤波','滤波 + Q40','仅滤波 − 原图','滤波后再压缩至 Q40','直接压缩至 Q40'],rows))
doc.append('''<h2>压缩相对各自起点的变化</h2>
<p>上排为逐图判假 logit 变化的中位数，下排为逐图判假概率变化的均值。实线为滤波后压缩，虚线为直接压缩。绿线为真图，橙线为假图。各图纵轴范围不同。</p>
<img src="response.png" alt="相对各自起点的响应曲线">
<p><a href="trends.csv">逐档变化及四分位数</a>　<a href="probability_contrasts.csv">逐图概率差与区间</a>　<a href="paired_fake_minus_real.csv">同内容假图变化减真图变化</a></p>
<small>概率差区间按 2,500 个独立内容组的均值 ± 1.96 倍标准误估计，逐点描述，未作多重比较校正。trends.csv 及配对表的概率按 0 至 1 表示，probability_contrasts.csv 的概率差单位为百分点。Q=0 表示未追加 JPEG。</small>
<h2>逐鉴伪器检测结果及配对差值</h2>
<p>0 真、1 假。判假分数越高越假，严格使用 p_fake &gt; 0.5，等价于判假 logit &gt; 0。FatFormer 用假类减真类 logit。BACC 为 TNR 与 TPR 的均值。单一生成器的宏平均同汇总值，真假数量相同，ACC 与 BACC 一致。比率单位为 %，差值为百分点，混淆矩阵以张计。</p>
<p>R05 完整框架采用冻结的 3 个种子，分别算指标再取均值，计数可为小数。FatFormer 和 C2P-CLIP 使用 R08 按 R05 流程重训的版本。没有新增训练或校准。</p>''')
methods = ['native_full',old,'raw_0','blur_0']+[a+'_'+str(q) for q in qs[1:] for a in ('raw','blur')]
for d,name in names.items():
    doc.append('<section><h3>'+name+'</h3>')
    doc.append(table(['方法']+fields,[[label(k)]+fmt(m.loc[(d,k)]) for k in methods[:4]+['raw_95','blur_95','raw_40','blur_40']]))
    for ref in (None,'native_full',old,'same'):
        title='所有档位' if ref is None else ('先滤波再压缩 − 同档直接压缩' if ref=='same' else '各处理结果 − '+label(ref))
        rows=[]
        for k in methods:
            z=m.loc[(d,k)]
            if ref=='same':
                if not k.startswith('blur_'):continue
                z=z-m.loc[(d,k.replace('blur','raw'))]
            elif ref:z=delta.loc[(d,k,ref)]
            rows.append([label(k)]+fmt(z,bool(ref)))
        doc.append('<details><summary>'+title+'</summary>'+table(['方法']+fields,rows)+'</details>')
    doc.append('</section>')
doc.append('''<p><a href="metrics_per_seed.csv">逐种子指标</a>　<a href="deltas_per_seed.csv">逐种子差值</a>　<a href="metrics_mean.csv">全部均值</a>　<a href="deltas_mean.csv">全部对照差值</a>　<a href="protocol.md">实验协议</a></p>
<h2>历史参照　/　独立列示</h2><p>R05 五万训练、三种子、AIGCDetectBenchmark 17 生成器等权宏平均。使用开发侧 FPR 5% 校准规则，外测实测 FPR 可以不同。此处数据集和阈值规则均与本次不同，不计算跨表差值。NPR 仅列历史记录。</p>''')
history=read('historical_r05_dev_fpr5')
doc.append(table(['鉴伪器','方法','AUC','ACC','BACC','TNR','TPR','FPR','precision','F1'],
                 [[names.get(row.detector,row.detector.upper()),'原图原头' if row.method=='original_head_full' else 'R05 完整框架']+
                  [pct(row[k]) for k in rates if k!='AP'] for _,row in history.iterrows()]))
doc.append('</html>')
(p/'results.html').write_text('\n'.join(doc), encoding='utf8')
output={f.name:digest(f) for f in p.iterdir() if f.suffix in ('.csv','.md','.npz','.png','.svg','.html')}
(p/'verified.json').write_text(json.dumps(dict(metrics=155,detectors=5,images=5000,excluded=0,files=output),indent=2))
print('OK')
