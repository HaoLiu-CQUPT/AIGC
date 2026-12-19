from stats07 import *
P=OUT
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
def draw(ds,c,source="all"):
    separate=source!="all"
    frame=c[(c.dataset==ds)&(c.group=='ALL')].set_index(['kernel','detector','branch','source','q']).sort_index()
    n=6800 if ds!='DDA' else 5000
    title='DDA  /  COCO-SD-2 验证集' if ds=='DDA' else 'AIGCDetectBenchmark'
    fig,axes=plt.subplots(4,5,figsize=(20,13.8),sharey='col')
    fig.subplots_adjust(left=.082,bottom=.083,right=.986,top=.865,wspace=.235,hspace=.32)
    fig.text(.023,.951,title,fontsize=20,weight='bold')
    subtitle='σ = 1 像素    /    原始实线各 '+f'{n//2:,}'+' 张    /    '+({'all':f'两条虚线均含全部 {n:,} 张输入','real':f'虚线仅用 {n//2:,} 张真图','fake':f'虚线仅用 {n//2:,} 张假图'}[source])
    fig.text(.023,.91,subtitle,fontsize=13,color='#485e73')
    for j,name in enumerate(names.values()):
        for i,ax in enumerate(axes[:,j]):
            k=kernels[i]
            for h,(branch,lab,color) in enumerate([('raw','real',blue),('raw','fake',orange),('G',source,blue),('GV',source,orange)]):
                tab=frame.loc[(k,name,branch,lab)].loc[Q]
                assert tab['n'].eq(n if lab=='all' else n//2).all()
                if h<2:ax.fill_between(range(6),tab.p25.values,tab.p75.values,color=color,alpha=.12,lw=0)
                ax.plot(range(6),tab['median'].values,color=color,lw=2.25 if h<2 else 2.1,
                        ls='-' if h<2 else (0,(4,2.5)),marker='o' if h<2 else ('s' if h==2 else '^'),
                        ms=4.4 if h<2 else 5.8,markerfacecolor=color if h<2 else 'white',markeredgewidth=1.45,clip_on=False)
            ax.axhline(0,color='#899bae',ls=':',lw=1.1,zorder=0)
            if i==0:ax.set_title(name,fontsize=16,weight='bold',pad=11)
            if j==0:
                pos=ax.get_position()
                fig.text(.026,(pos.y0+pos.y1)/2,f'{k}×{k}',ha='center',va='center',fontsize=17,weight='bold')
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
    fig.text(.023,.022,'横轴为 JPEG 质量，向右压缩增强。纵轴为判假 logit 变化 Δz 的中位数，各分支从各自未追加 JPEG 的起点算起。每列共用纵轴，阴影为原图四分位区间。',fontsize=12,color='#415d76')
    fname=ds+('_'+source if separate else '')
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
    import zipfile
    c=read('curves')
    s=read('similarity')
    m=read('metrics_mean')
    b=read('deltas_mean')
    gaps=read('branch_gap')
    g=gaps[(gaps.source=='all')&(gaps.q==40)].set_index(['dataset','detector','kernel']).sort_index()
    paired=read('paired_change_from_7')
    summary=[]
    doc=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>高斯核尺寸与 JPEG 响应</title>
<style>
body{margin:auto;padding:28px 3vw 100px;max-width:1580px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#172e48;background:#f6f9fc}
h1,h2{line-height:1.3}h1{font-size:31px}h2{margin-top:38px;font-size:23px}p{max-width:1050px}a{color:#0769ad}img{width:100%;margin:16px 0}
section,details{margin:12px 0;padding:16px 20px;background:white;border:1px solid #e0e6ed;border-radius:9px}
summary{cursor:pointer;font-weight:bold}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%;white-space:nowrap}
th,td{padding:7px 10px;border-bottom:1px solid #e4ebf2;text-align:right}th{background:#e8eff5}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#f0f5fa;font-weight:bold}
tr:hover{background:#eef6ff}.wrap{overflow:auto}small{font-size:14px;color:#49677e}nav{color:#396176;font-weight:bold}
</style><nav>J07　 /　2026-12-18　　<a href="#AIGCDetectBenchmark">AIGCDetectBenchmark</a>　<a href="#DDA">DDA 验证集</a>　<a href="#metrics">完整检测指标</a></nav>
<h1>更换高斯核尺寸，JPEG 响应有多大变化？</h1>
<p>固定 σ 为 1 像素，四种核的截断半径依次为 1、2、3、4 像素。按同一图像、同一 SD2.1 VAE 种子配对。7×7 沿用 J06，另三档重跑。实线按原始标签分组，蓝色为真，橙色为假。两条虚线都包含全部输入，蓝色为高斯滤波，橙色为高斯滤波后再做 VAE 重建。</p>
<p>每路独立追加 JPEG，逐张计算 Δz = z(JPEG_Q(u)) − z(u)，取中位数。各分支起点不同，正值表示比本分支压缩前更倾向于判假。Δz 和两线间距都不等于检测准确率。点击图片可查看矢量图。</p>''']
    for ds in sets:
        for source in ['all','real','fake']:draw(ds,c,source)
        title='AIGCDetectBenchmark　/　已见抽样 6,800 张，17 组各 200 真、200 假' if ds!='DDA' else 'DDA COCO-SD-2　/　开发验证 5,000 张，2,500 对真图与 SD2.1 假图'
        doc.append(f'<h2 id="{ds}">{title}</h2><a href="{ds}.svg"><img src="{ds}.png" alt="四档高斯核对照"></a>')
        doc.append('<h3>Q40 两条虚线的 Δz 中位数</h3><p>每格依次为蓝虚线 / 橙虚线。相同列内核尺寸一致，分数尺度仅在同一鉴伪器内可比。</p>')
        doc.append(table(['鉴伪器']+[f'{k}×{k}' for k in kernels],[[name]+[f'{g.loc[(ds,name,k)].G:+.3f} / {g.loc[(ds,name,k)].GV:+.3f}' for k in kernels] for name in names.values()]))
        doc.append('<h3>五档响应与 7×7 的差距</h3><p>每个值是 Q95、90、80、60、40 上虚线中位数相对对应 7×7 虚线的平均绝对差，单位为 logit。最后两列是 Q40 逐图满足条件的比例。G 表示高斯，GV 表示高斯加 VAE。</p>')
        rows=[]
        for name in names.values():
            for k in kernels:
                part=paired[(paired.dataset==ds)&(paired.detector==name)&(paired.kernel==k)&(paired.source=='all')]
                mae=part.groupby('branch').delta_medians.apply(lambda x:x.abs().mean())
                v=g.loc[(ds,name,k)]
                rows.append([name,f'{k}×{k}',f'{mae.G:.4f}',f'{mae.GV:.4f}',f'{100*v.fraction_G_above_GV:.2f}%',f'{100*v.fraction_G_positive_GV_negative:.2f}%'])
                summary.append(dict(dataset=ds,detector=name,kernel=k,MAE_G_to_7=mae.G,MAE_GV_to_7=mae.GV,**v.to_dict()))
        doc.append(table(['鉴伪器','核','G 五档差','GV 五档差','G > GV','G > 0 且 GV < 0'],rows))
        doc.append('<details><summary>与原真假实线的接近程度</summary><p>同色实虚线相对起点同号数、从起点起相邻升降同向数、五个 JPEG 档的平均绝对差。两种计数均以 5 为分母。</p>')
        rows=[]
        for name in names.values():
            for k in kernels:
                line=[name,f'{k}×{k}']
                for branch,l in [('G','real'),('GV','fake')]:
                    r=s[(s.dataset==ds)&(s.detector==name)&(s.group=='ALL')&(s.kernel==k)&(s.branch==branch)&(s.reference==l)].iloc[0]
                    line.extend([int(r.same_sign),int(r.same_step),f'{r.MAE:.3f}'])
                rows.append(line)
        doc.append(table(['鉴伪器','核','蓝同号','蓝同向','蓝差','橙同号','橙同向','橙差'],rows)+'</details>')
        for kind,l in [('real','真图'),('fake','假图')]:
            doc.append(f'<details><summary>虚线仅使用{l}，实线不变</summary><img src="{ds}_{kind}.png" alt="{l}输入"></details>')
    pd.DataFrame(summary).to_csv(P/'summary.csv',index=False)
    doc.append('''<h2 id="metrics">原始标签下的检测指标</h2>
<p>两套样本共 11,800 张，排除 0 张。标签 0 真 1 假，z 越高越假，严格 z &gt; 0 即 p_fake &gt; 0.5。FatFormer 用假类减真类 logit。BACC 为 TNR 与 TPR 均值。比率单位为 %，差值为百分点。每组真假等量，ACC 与 BACC 一致。Q=0 为未追加 JPEG。</p>
<p>原图基线为完整冻结原分类头。R05 完整框架为 3 个种子逐项平均，计数可有小数，FatFormer、C2P-CLIP 使用 R08 重训版。无新增训练或阈值校准。下表为同图汇总，生成器等权宏平均及分组结果见 CSV，DDA 仅有一个生成器。</p>''')
    for ds in sets:
        doc.append('<h3>'+ds+'</h3>')
        for n in names.values():
            doc.append('<details><summary>'+n+'</summary>')
            for ref in (None,'native_full',old):
                data=m if ref is None else b[b.method_ref==ref]
                z=data[(data.dataset==ds)&(data.detector==n)&(data.group=='ALL')].set_index(['kernel','method']).sort_index()
                rows=[[label(method),'—']+fmt(z.loc[(7,method)],bool(ref)) for method in ['native_full',old]+[f'raw_{q}' for q in Q]]
                for q in Q:
                    for k in kernels:
                        for branch in ['G','GV']:
                            method=f'{branch}_{q}'
                            rows.append([label(method),f'{k}×{k}']+fmt(z.loc[(k,method)],bool(ref)))
                doc.append('<h4>'+('汇总值' if ref is None else '相对'+label(ref)+'的差值')+'</h4>')
                doc.append(table(['方法','核',*RATES,*COUNTS[3:]],rows))
            doc.append('</details>')
    doc.append('<h3>历史参照</h3><p>R05 五万训练、三种子、A01 全部 17 组等权宏平均，开发侧 FPR 5% 校准。与本次抽样或操作点不同，单列回顾，未计算跨表差值。</p>')
    fields=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']
    doc.append(table(['鉴伪器','方法']+fields,[[names.get(row.detector,row.detector.upper()),'原图原头' if row.method=='original_head_full' else 'R05']+[f'{row[k]*100:.2f}' for k in fields] for _,row in read('historical_r05_dev_fpr5').iterrows()]))
    doc.append('<h3>数据文件</h3>'+ '　'.join(f'<a href="{n}.csv">{txt}</a>' for n,txt in [('summary','摘要'),('curves','全部曲线'),('similarity','相似度'),('paired_delta_z','逐图响应差'),('branch_gap','两路差异'),('paired_change_from_7','响应相对 7×7'),('metrics_mean','全指标'),('deltas_mean','对照差值'),('metrics_change_from_7','指标相对 7×7'),('metrics_per_seed','各种子'),('deltas_per_seed','各种子差值')])+'</html>')
    (P/'results.html').write_text('\n'.join(doc),encoding='utf8')
    files={f.name:sha(f) for f in P.iterdir() if f.suffix in ['.csv','.md','.png','.svg','.html']}
    with zipfile.ZipFile(P/'J07_report.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(P/f,f)
    files['J07_report.zip']=sha(P/'J07_report.zip')
    dump(P/'verified.json',dict(utc=utc(),files=files))
if __name__=='__main__':
    while not (P/'stats_done.json').exists():time.sleep(10)
    report()
