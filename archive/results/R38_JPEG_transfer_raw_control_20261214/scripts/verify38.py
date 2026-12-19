from base38 import *
from trend38 import plt,pd
from statistics_r21 import RATES,COUNTS
from external_sources import R29
from heads import DETS,ARMS
import shutil
def read(name):return pd.read_csv(OUT/(name+'.csv'),keep_default_na=False,na_values=[''])
D={'aiginow':'AIGI-Now','chameleon':'Chameleon','a01':'AIGCDetectBenchmark',DA:'DDA 验证'}
T={NATIVE:'官方原头',ALIGNED:'同视野原头',OLD:'R05 完整框架','linear':'纯线性','mlp':'纯 MLP','null':'零差分','R29fixed':'R29 固定','R29':'R29 自适应'}
def table(headers,rows):
    return ['| '+' | '.join(map(str,headers))+' |','|'+('|'.join('---' for _ in headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows]+['']
def training():
    hist=read('epochs')
    tasks=read('training')
    fig,ax=plt.subplots(2,3,figsize=(14,7))
    for i,d in enumerate(DETS):
        for j,m in enumerate(ARMS):
            a=ax[i,j]
            for k,s in enumerate(SEEDS):
                sub=hist[(hist.detector==d)&(hist.arm==m)&(hist.seed==s)]
                row=tasks[(tasks.detector==d)&(tasks.arm==m)&(tasks.seed==s)].iloc[0]
                a.plot(sub.epoch,100*sub.train_BACC,color='#1979a9',lw=1,alpha=.66,label=None if k else '训练')
                a.plot(sub.epoch,100*sub.val_BACC,color='#d45326',lw=1.1,alpha=.7,label=None if k else '验证')
                a.scatter([row.selected_epoch],[100*row.val_BACC],s=30,color='#8e2c14',label=None if k else '选中权重')
            a.set_title(DISPLAY[d]+'   /   '+T[m])
            a.grid(axis='y',alpha=.14)
            if i==1:a.set_xlabel('Epoch')
            if j==0:a.set_ylabel('BACC (%)')
    fig.subplots_adjust(top=.83,wspace=.23,hspace=.33)
    fig.text(.065,.928,'DDA 原图训练   /   三个种子的学习曲线',weight='bold',fontsize=18)
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.97),ncol=3,frameon=False)
    fig.savefig(OUT/'learning.png',dpi=140)
    plt.close(fig)
    return tasks
def main():
    check('verify')
    while not (OUT/'completed.json').exists():time.sleep(6)
    for _ in range(60):
        log=(OUT/'logs/summary.log').read_text()
        if 'Traceback' in log or 'VERIFIED' in log:break
        time.sleep(2)
    for f,h in metadata(OUT/'completed.json')['sha256'].items():verified(OUT/f,h)
    tasks=training()
    for n in ('training_details.csv','epoch_metrics.csv'):
        if (R29/n).exists():shutil.copyfile(R29/n,OUT/('R29_'+n))
    means=read('metrics_mean')
    per=read('metrics_per_seed')
    intervals=read('intervals')
    delta=read('diff_mean')
    assert len(tasks)==18 and (tasks.early_stopped|(tasks.executed_epochs==500)).all()
    counts=per[~per.group.str.endswith('MACRO')]
    assert np.allclose(counts[['TN','FP','FN','TP']].sum(axis=1),counts.N)
    assert np.allclose((counts.TN+counts.TP)/counts.N,counts.ACC)
    assert np.allclose(counts.TP/(counts.FN+counts.TP),counts.TPR)
    assert np.allclose(counts.TN/(counts.TN+counts.FP),counts.TNR)
    assert np.allclose((per.TNR+per.TPR)/2,per.BACC) and np.allclose(per.FPR+per.TNR,1)
    balanced=per[(per.group=='ALL')&(per.ds!='a01')]
    assert np.allclose(balanced.BACC,balanced.ACC,atol=1e-12)
    assert set(per.ds)==set(D)
    M=means.set_index(['ds','d','group','method'])
    intervals=intervals.set_index(['ds','d','method','ref'])
    pairs=[('linear',NATIVE),('mlp',NATIVE),('R29fixed','null'),('R29','mlp'),('R29',NATIVE),('R29',OLD)]
    rows=[];gains=[]
    fig,axes=plt.subplots(1,3,figsize=(14,5.3),sharey=True)
    names=[]
    for i,(ds,d) in enumerate((ds,d) for ds in list(D)[:3] for d in DETS):
        name=DISPLAY[d]+'   /   '+D[ds].replace('AIGCDetectBenchmark','A01')
        names.append(name)
        rows.append([DISPLAY[d],D[ds]]+[f"{100*M.loc[(ds,d,'ALL',m),'BACC']:.2f}" for m in T])
        for j,(m,ref) in enumerate(pairs):
            r=intervals.loc[(ds,d,m,ref)]
            rr=M.loc[(ds,d,'ALL',m)]
            base=M.loc[(ds,d,'ALL',ref)]
            point,lo,hi=[100*r[k] for k in ['delta_BACC','low','high']]
            assert np.isclose(point,100*(rr.BACC-base.BACC))
            gains.append([DISPLAY[d],D[ds],T[m]+' − '+T[ref],f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]']+[f'{100*(rr[k]-base[k]):+.2f}' for k in ['AUC','ACC','TNR','TPR','FPR','precision','F1']])
            if j in (1,2,3):
                a=axes[{1:0,2:2,3:1}[j]]
                a.errorbar(point,5-i,xerr=hi-point,fmt='o',color='#2369a5' if point>0 else '#c95432',capsize=3)
                a.annotate(f'{point:+.2f}',(point,5-i),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10)
                a.set_title(T[m]+' − '+T[ref],fontsize=13)
    for a in axes:
        a.axvline(0,color='#85909d',ls=':',lw=1)
        a.grid(axis='y',alpha=.13)
        a.set_yticks(range(6));a.set_yticklabels(names[::-1])
        a.set_ylim(-.6,5.72);a.margins(x=.16)
        a.set_xlabel('BACC 差值（百分点）')
    fig.subplots_adjust(top=.78,bottom=.16,left=.18,right=.985,wspace=.16)
    fig.text(.035,.92,'只用 DDA 原图能带来多少提升？加入真实压缩响应后还剩多少？',fontsize=17,weight='bold')
    fig.text(.035,.855,'三种子均值。横线为同一样本差异的近似 95% 区间。A01 为 AIGCDetectBenchmark 全部历史有效图。各列横轴刻度不同。',color='#435369')
    fig.savefig(OUT/'gains.png',dpi=145)
    plt.close(fig)
    lines=['# R38 检测结果和训练详表','','0 真、1 假。判假分数为 fake logit，越高越假，严格 > 0 等价于概率 > 0.5。无阈值搜索。BACC = (TNR + TPR) / 2。下表按三个种子分别求指标后取均值，原头只有一个冻结版本。','',
        '## 三个外测集的汇总 BACC（%）','']+table(['鉴伪器','数据集',*T.values()],rows)
    lines+=['![配对差异](gains.png)','','## 增量和代价（百分点）','','区间按同一内容组聚类，使用三种子平均逐图正确率的 BACC 影响函数及正态近似。A01 按历史 component_id，AIGI-Now 按文件主名配对，Chameleon 按单图。未包含训练、种子选择和样本抽取方案的不确定性，未校正多重比较。FPR 上升表示误报增加。','']+table(['鉴伪器','数据集','比较','ΔBACC [95%]','ΔAUC','ΔACC','ΔTNR','ΔTPR','ΔFPR','ΔP','ΔF1'],gains)
    lines+=['## 训练与早停','','每行是一个独立训练。BCE 和 BACC 取选中轮，训练和验证 BACC 单位为 %。训练详情见 [协议](control.md)，[逐轮完整数据](epochs.csv) 含对比损失、总损失和完整混淆计数。','','![训练曲线](learning.png)','']
    lines+=table(['鉴伪器','对照','种子','参数','选中/实际轮','步数','秒','训练/验证 BCE','训练/验证 BACC'],[[DISPLAY[r.detector],T[r.arm],r.seed,r.parameters,f'{r.selected_epoch}/{r.executed_epochs}',r.steps,round(r.seconds,1),f'{r.train_BCE:.4f} / {r.val_BCE:.4f}',f'{r.train_BACC*100:.2f} / {r.val_BACC*100:.2f}'] for r in tasks.itertuples()])
    lines+=['## 全指标','','比率为百分数，P 为 precision。ALL 行混淆计数为三个种子的均值，逐种子整数见 [完整表](metrics_per_seed.csv)。MACRO 是生成器等权均值，混淆矩阵不作宏平均。开发集只列同验证样本上的比较。Chameleon 无生成器标签。','']
    for ds in [*DS,'a01',DA]:
        for d in DISPLAY:
            sub=means[(means.ds==ds)&(means.d==d)&(means.group.isin(['ALL','MACRO']))]
            if not len(sub):continue
            lines+=['### '+D[ds]+' · '+DISPLAY[d],'']
            lines+=table(['组','方法','N','AUC','ACC','BACC','TNR','TPR','FPR','P','F1','AP','TN / FP / FN / TP'],[[r.group,T.get(r.method,r.method),int(r.N)]+[f'{100*getattr(r,k):.2f}' for k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1','AP']]+['—' if r.group=='MACRO' else ' / '.join(f'{float(getattr(r,k)):.1f}' for k in ['TN','FP','FN','TP'])] for r in sub.itertuples()])
    lines+=['## 历史锚点，独立口径','','历史 R05 5 万训练、3 seed、A01 的 17 生成器 MACRO，dev_fpr5 使用开发侧阈值。该表不参与上面的固定 0.5 比较。','']
    lines+=table(['鉴伪器','方法','AUC','ACC','BACC','TNR','TPR','FPR','P','F1'],[[DISPLAY[r.detector],r.method]+[f'{100*getattr(r,k):.2f}' for k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']] for r in read('historical_r05_dev_fpr5').itertuples()])
    lines+=['[逐种子与逐生成器全指标](metrics_per_seed.csv) · [完整配对差值](diff_per_seed.csv) · [均值](metrics_mean.csv) · [差值均值](diff_mean.csv) · [汇总区间](intervals.csv)','','CSV 中 null 表示零差分对照，导入 pandas 时使用 keep_default_na=False。']
    (OUT/'TABLES_ZH.md').write_text('\n'.join(lines)+'\n')
    print('VERIFIED',len(per),len(delta),flush=True)
if __name__=='__main__':main()
