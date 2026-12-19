from stats06 import *
from matplotlib import font_manager
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import html
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'text.color':'#192f49',
                     'axes.labelcolor':'#213d5a','xtick.color':'#364f68','ytick.color':'#364f68','font.size':11,'svg.fonttype':'path'})
blue='#1377c3'
orange='#e45b1d'
legend=['原始真图','原始假图','仅高斯滤波','高斯滤波 + VAE']
def draw(ds,c,separate=False):
    frame=c[(c.dataset==ds)&(c.group=='ALL')].set_index(['detector','branch','source','q']).sort_index()
    n=6800 if ds!='DDA' else 5000
    title='DDA  /  COCO-SD-2 验证集' if ds=='DDA' else 'AIGCDetectBenchmark'
    fig,axes=plt.subplots(2 if separate else 1,5,figsize=(20,9.6 if separate else 5.85),squeeze=False,sharey='col')
    fig.subplots_adjust(left=.05,bottom=.13 if separate else .195,right=.99,top=.805 if separate else .715,wspace=.23,hspace=.38)
    fig.text(.02,.943 if separate else .914,title,fontsize=19,weight='bold')
    subtitle=('虚线按原始标签分开，每行各取 '+f'{n//2:,}'+' 张，实线保持不变' if separate else
        '原图实线各 '+f'{n//2:,}'+' 张，虚线各含全部 '+f'{n:,}'+' 张输入')
    fig.text(.02,.887 if separate else .824,subtitle,fontsize=13,color='#485e73')
    for j,name in enumerate(names.values()):
        for i,ax in enumerate(axes[:,j]):
            source=(['real','fake'][i] if separate else 'all')
            for h,(branch,lab,color) in enumerate([('raw','real',blue),('raw','fake',orange),('G',source,blue),('GV',source,orange)]):
                tab=frame.loc[(name,branch,lab)].loc[Q]
                assert tab['n'].eq(n if lab=='all' else n//2).all()
                if h<2:ax.fill_between(range(6),tab.p25.values,tab.p75.values,color=color,alpha=.12,lw=0)
                ax.plot(range(6),tab['median'].values,color=color,lw=2.25 if h<2 else 2.1,
                        ls='-' if h<2 else (0,(4,2.5)),marker='o' if h<2 else ('s' if h==2 else '^'),
                        ms=4.4 if h<2 else 5.8,markerfacecolor=color if h<2 else 'white',markeredgewidth=1.45,clip_on=False)
            ax.axhline(0,color='#899bae',ls=':',lw=1.1,zorder=0)
            ax.set_title(name,fontsize=15,weight='bold',pad=12)
            if j==0:ax.set_ylabel(('真图输入   ' if i==0 else '假图输入   ')+'Δz' if separate else '判假分数变化   Δz',fontsize=13)
            ax.set_xticks(range(6),['起点','95','90','80','60','40'])
            ax.tick_params(length=0,pad=6)
            ax.set_xlim(-.04,5.10)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=4))
            ax.margins(y=.1)
            ax.grid(axis='y',color='#e0e6ed',lw=.8)
            ax.set_axisbelow(True)
            for edge in ['top','right']:ax.spines[edge].set_visible(False)
            for edge in ['bottom','left']:ax.spines[edge].set_color('#9cadbe')
    fig.legend(axes[0,0].lines[:4],legend,loc='upper right',bbox_to_anchor=(.99,.977),frameon=False,ncol=4,fontsize=13.5,handlelength=3.3)
    fig.text(.02,.045 if separate else .052,'横轴为 JPEG 质量，向右压缩增强。每条线均以本分支尚未追加 JPEG 时为起点，逐图计算 Δz 后取中位数。阴影为原图的 25% 至 75% 分位区间。',fontsize=12,color='#415d76')
    fname=ds+('_by_label' if separate else '')
    fig.savefig(P/(fname+'.png'),dpi=160)
    fig.savefig(P/(fname+'.svg'))
    fig.savefig(P/(fname+'_preview.png'),dpi=75)
    plt.close(fig)

def table(cols,rows):
    return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def read(name):
    return pd.read_csv(P/(name+'.csv'))
def label(k):
    if k=='native_full':return '原图原头'
    if k==old:return 'R05 完整框架'
    a,q=k.split('_')
    return dict(raw='对齐原图',G='高斯',GV='高斯 + VAE')[a]+(' + Q'+q if q!='0' else '')
def fmt(row,delta=False):
    return [(f'{row[f]*100:+.2f}' if delta else f'{row[f]*100:.2f}') for f in RATES]+[f'{row[f]:.2f}'.removesuffix('.00') for f in COUNTS[3:]]
def report():
    c=read('curves')
    s=read('similarity')
    m=read('metrics_mean')
    b=read('deltas_mean')
    doc=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>高斯滤波与 VAE 重建的 JPEG 响应</title>
<style>
body{margin:auto;padding:32px 3vw 100px;max-width:1580px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#172e48;background:#f6f9fc}
h1,h2{line-height:1.3}h1{font-size:31px}h2{margin-top:38px;font-size:23px}p{max-width:1050px}a{color:#0769ad}img{width:100%;margin:16px 0}
section,details{margin:12px 0;padding:16px 20px;background:white;border:1px solid #e0e6ed;border-radius:9px}
summary{cursor:pointer;font-weight:bold}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%;white-space:nowrap}
th,td{padding:7px 10px;border-bottom:1px solid #e4ebf2;text-align:right}th{background:#e8eff5}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#f0f5fa;font-weight:bold}
tr:hover{background:#f1f7fe}.wrap{overflow:auto}small{font-size:14px;color:#49677e}nav{color:#396176;font-weight:bold}
</style><nav>J06　 /　2026-12-17　　<a href="#AIGCDetectBenchmark">截图样本</a>　<a href="#DDA">DDA 验证集</a>　<a href="#metrics">完整检测指标</a></nav>
<h1>高斯滤波与 VAE 重建能否复现真假图的压缩响应？</h1>
<p>每张图先做一次 7×7 高斯滤波，σ 为 1 像素。<b style="color:#1377c3">蓝虚线</b>使用这份滤波图，<b style="color:#d64d13">橙虚线</b>使用它经过冻结 SD2.1 VAE 的重建图。两路都包含所有原始真图和假图。VAE 按历史逐图种子从后验采样一次，质量档和鉴伪器间共用。原始标签不变。</p>
<p>从各自未追加 JPEG 的图独立编码。逐张计算 Δz = z(JPEG_Q(u)) − z(u)，再取中位数。正值表示比压缩前更倾向于判假。每个子图的纵轴独立。曲线接近仅反映样本总体的压缩响应，不能直接判断单张图真伪。</p>''']
    for ds in sets:
        draw(ds,c)
        draw(ds,c,True)
        title='AIGCDetectBenchmark　/　已见外测抽样 6,800 张，17 组各 200 真、200 假' if ds!='DDA' else 'DDA COCO-SD-2　/　开发验证 5,000 张，2,500 对真图与 SD2.1 假图'
        doc.append(f'<h2 id="{ds}">{title}</h2><a href="{ds}.svg"><img src="{ds}.png" alt="四线对照"></a>')
        doc.append('''<h3>同色曲线是否接近</h3><p>符号一致指 Δz 相对起点同号。升降一致从起点起，比较相邻两档变化方向。两项均为 5 次比较。平均绝对差是五个 JPEG 档位上两条中位曲线的平均绝对距离，越小越接近。异色差作为另一条原始实线的参照。同一鉴伪器内比较，避免跨模型分数尺度差异。</p>''')
        cmp=s[(s.dataset==ds)&(s.group=='ALL')].set_index(['detector','branch','reference']).sort_index()
        rows=[]
        for n in names.values():
            for branch,ref,op,l in [('G','real','fake','高斯 ↔ 真'),('GV','fake','real','高斯 + VAE ↔ 假')]:
                r=cmp.loc[(n,branch,ref)]
                rows.append([n,l,f'{r.same_sign:.0f}/5',f'{r.same_step:.0f}/5',f'{r.MAE:.3f}',f"{cmp.loc[(n,branch,op),'MAE']:.3f}",f'{r.reference_Q40:+.3f}',f'{r.Q40:+.3f}'])
        doc.append(table(['鉴伪器','比较','符号一致','升降一致','同色平均绝对差','异色平均绝对差','实线 Q40','虚线 Q40'],rows))
        doc.append(f'<details><summary>分别只用真图、只用假图生成两条虚线</summary><img src="{ds}_by_label.png" alt="按源图标签分层"></details>')
    doc.append('''<h2 id="metrics">原始标签下的检测结果</h2>
<p>本轮两套样本共 11,800 张，排除 0 张。0 真、1 假，严格 z &gt; 0 即 p_fake &gt; 0.5 判假。FatFormer 用假类减真类 logit。BACC = (TNR + TPR)/2。比率为 %，差值为百分点。各组真假数量相同，ACC 与 BACC 一致。没有新训练或校准。</p>
<p>原图基线是完整冻结原头。R05 完整框架为历史三种子逐项平均，计数可有小数，FatFormer、C2P-CLIP 用 R08 重训版。下表为汇总。生成器等权宏平均及分组结果见 CSV，DDA 仅一个生成器。Q=0 表示未追加 JPEG。</p>''')
    for ds in sets:
        doc.append('<h3>'+ds+'</h3>')
        for n in names.values():
            methods=['native_full',old]+[f'{a}_{q}' for q in Q for a in ('raw','G','GV')]
            doc.append('<details><summary>'+n+'</summary>')
            for ref in [None,'native_full',old]:
                data=m if ref is None else b[b.method_ref==ref]
                rows=data[(data.dataset==ds)&(data.detector==n)&(data.group=='ALL')].set_index('method')
                doc.append('<h4>'+('汇总值' if ref is None else '相对'+label(ref)+'的差值')+'</h4>')
                doc.append(table(['方法',*RATES,*COUNTS[3:]],[[label(k)]+fmt(rows.loc[k],ref is not None) for k in methods]))
            doc.append('</details>')
    doc.append('''<h3>历史参照</h3><p>R05 五万训练、三种子、A01 全部 17 组等权宏平均，开发侧 FPR 5% 校准。与本次抽样或操作点不同，单列回顾，不作跨表差值。</p>''')
    fields=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']
    doc.append(table(['鉴伪器','方法']+fields,[[names.get(row.detector,row.detector.upper()),'原图原头' if row.method=='original_head_full' else 'R05']+[f'{row[k]*100:.2f}' for k in fields] for _,row in read('historical_r05_dev_fpr5').iterrows()]))
    doc.append('<h3>数据文件</h3>'+ '　'.join(f'<a href="{n}.csv">{txt}</a>' for n,txt in [('curves','所有曲线'),('similarity','相似度'),('paired_delta_z','逐图响应差汇总'),('metrics_mean','全指标'),('deltas_mean','对照差值'),('metrics_per_seed','各种子'),('deltas_per_seed','各种子差值')])+'</html>')
    (P/'results.html').write_text('\n'.join(doc),encoding='utf8')
    dump(P/'verified.json',dict(utc=utc(),files={f.name:sha(f) for f in P.iterdir() if f.suffix in ['.csv','.md','.npz','.png','.svg','.html']}))
if __name__=='__main__':report()
