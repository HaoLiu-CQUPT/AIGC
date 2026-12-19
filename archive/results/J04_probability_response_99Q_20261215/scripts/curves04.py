"""Aggregate full-quality logits only when every sampled image has been scored."""
from worker04 import *
import csv,zipfile,math
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
NAMES={'a01':'AIGCDetectBenchmark','aiginow':'AIGI-Now','chameleon':'Chameleon'}
POOLS=dict(a01=152581,aiginow=21912,chameleon=26009)
Q=np.arange(99,0,-1)
BLUE='#146DB4'
INK='#132535'
MUTE='#415971'
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#728194',
                     'axes.linewidth':.7,'axes.unicode_minus':False,'font.size':10,'text.color':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.labelcolor':INK,'svg.fonttype':'path'})
def compute(ds):
    plan=metadata(OUT/'ready.json')
    records=metadata(verified(OUT/'samples.json',plan['manifest_sha256']))[ds]
    assert len(records)==DS[ds]
    values={};details={}
    cache=np.load(verified(OUT/'cached.npz',plan['cache_sha256']))
    for d in DETS:
        raw=np.full((DS[ds],100),np.nan,dtype=np.float32)
        new=0;replay=0.
        for section,i,end,f in parts(d):
            if ds!=section:continue
            info=metadata(f.with_suffix('.json'))
            assert (ds,i,end,d)==(info['ds'],info['start'],info['stop'],info['d'])
            block=np.load(verified(f.with_suffix('.npy'),info['sha256']))
            assert block.shape==(end-i,100)
            raw[i:end]=block
            new+=info['new_forwards']
            replay=max(replay,info['replay_max'][ds])
        assert new==len(missing(ds))*len(records)
        assert np.isfinite(raw).all()
        known=[0]+(Q12 if ds=='a01' else Q5)
        assert np.array_equal(raw[:,known],cache[ds+'_'+d])
        probs=sigmoid(raw)
        out=np.abs(probs[:,Q]-probs[:,0:1]).mean(0)
        assert len(out)==99 and np.all((out>=0)&(out<=1))
        for j in range(99):
            q=99-j
            compare=np.abs(1/(1+np.exp(-raw[:,q].astype(float)))-1/(1+np.exp(-raw[:,0].astype(float))))
            assert abs(compare.mean()-out[j])<1e-12
        values[d]=out
        details[d]=dict(N=len(raw),new_forwards=new,previous_JPEG_scores=len(records)*(len(known)-1),
                        max_abs_logit_replay=replay,missing=0,logits_hash=hashlib.sha256(raw.tobytes()).hexdigest())
    return values,details

def panel(ax,arr,title,cap=None):
    ax.set_title(title,fontsize=13.5,fontweight='bold',pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDE5EC',lw=.7)
    ax.plot(Q,arr,lw=1.85,color=BLUE,solid_joinstyle='round',solid_capstyle='round',zorder=2)
    ax.scatter([99,1],[arr[0],arr[-1]],s=19,color=BLUE,edgecolors='white',linewidths=.5,zorder=3,clip_on=False)
    ax.set_xlim(100,0)
    ax.set_xticks([99,80,60,40,20,1])
    ax.set_ylim(0,(max(arr) if cap is None else cap)*1.10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,1.5,2,2.5,3,4,5,6,8,10]))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f' if ax.get_ylim()[1]<.075 else '%.2f'))
    ax.tick_params(length=2.5,pad=4,labelsize=9.5)
def emit(fig,name):
    for ext in ('png','svg'):
        fig.savefig(OUT/(name+'.'+ext),dpi=200,facecolor='white')
    fig.savefig(OUT/(name+'_preview.png'),dpi=91,facecolor='white')
    plt.close(fig)
def draw(ds,values):
    n=DS[ds]
    fig,axes=plt.subplots(1,5,figsize=(16,4.35))
    fig.subplots_adjust(left=.068,right=.978,top=.69,bottom=.22,wspace=.32)
    fig.text(.02,.91,NAMES[ds]+'  /  JPEG 压缩后，原分类头的判假概率变化有多大？',fontsize=17,weight='bold')
    fig.text(.02,.81,f'抽样 {n:,} 张（真图 {n//2:,} 张，假图 {n//2:,} 张）  ·  历史有效样本 {POOLS[ds]:,} 张',fontsize=11.5,color=MUTE)
    fig.text(.98,.81,'每条曲线汇总全部抽样，逐档计算 99 个点。',ha='right',fontsize=11.5,color=MUTE)
    for ax,(d,display) in zip(axes,DETS.items()):panel(ax,values[d],display)
    axes[0].set_ylabel('判假概率差绝对值的均值',labelpad=8,fontsize=10.5)
    fig.text(.5,.055,'横轴为 JPEG 质量，从 99 到 1，向右压缩增强。纵轴先对每张图求压缩前后判假概率之差的绝对值，再取平均。各子图纵轴刻度不同。',color=MUTE,ha='center',fontsize=10.5)
    emit(fig,NAMES[ds])
def compare(allvals):
    fig,axes=plt.subplots(3,5,figsize=(16,9.6))
    fig.subplots_adjust(left=.063,right=.98,top=.845,bottom=.10,wspace=.33,hspace=.54)
    fig.text(.02,.95,'三个数据集的 JPEG 判假概率响应',weight='bold',fontsize=18)
    fig.text(.02,.903,'下方每一列使用相同的纵轴刻度。每张图独立压缩，先取判假概率变化的绝对值，再对全部抽样求平均。',fontsize=11.5,color=MUTE)
    for i,(ds,name) in enumerate(NAMES.items()):
        for j,(d,display) in enumerate(DETS.items()):
            ax=axes[i,j]
            panel(ax,allvals[ds][d],display if i==0 else '',max(allvals[k][d].max() for k in NAMES))
        fig.text(.023,axes[i,0].get_position().y1+(.053 if i==0 else .014),name+'   /   '+format(DS[ds],',')+' 张',weight='bold',fontsize=11.5,color=BLUE)
    fig.text(.5,.025,'JPEG 质量从 99 递减至 1，向右压缩增强。纵轴以概率为单位，0.10 表示平均绝对变化为 10 个百分点。',ha='center',fontsize=11,color=MUTE)
    emit(fig,'Comparison')
def writecsv(name,items):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','sample_n','jpeg_quality',*DETS.values()])
        for ds,v in items.items():
            for j,q in enumerate(Q):w.writerow([NAMES[ds],DS[ds],q,*[float(v[d][j]) for d in DETS]])
def main():
    allvals={};stats={}
    for ds in DS:
        while not all(f.with_suffix('.json').exists() for d in DETS for s,_,_,f in parts(d) if s==ds):
            if (OUT/'failure.json').exists():raise RuntimeError('Check failure.json')
            time.sleep(30)
        allvals[ds],stats[ds]=compute(ds)
        writecsv(NAMES[ds],{ds:allvals[ds]})
        draw(ds,allvals[ds])
        dump(OUT/(ds+'_verified.json'),stats[ds])
        print(utc(),ds,'verified',flush=True)
    while not (OUT/'finished.json').exists():
        if (OUT/'failure.json').exists():raise RuntimeError('Check failure.json')
        time.sleep(10)
    assert not metadata(OUT/'finished.json')['failed']
    total=sum(v['new_forwards'] for dataset in stats.values() for v in dataset.values())
    assert total==sum(len(missing(ds))*DS[ds]*5 for ds in DS)
    assert sum(metadata(f)['forwards'] for f in (OUT/'workers').glob('*.json'))==total
    compare(allvals)
    writecsv('probability_change',{ds:allvals[ds] for ds in NAMES})
    files=[name+'.'+ext for name in [*NAMES.values(),'Comparison'] for ext in ('png','svg')]+['probability_change.csv','README.md','protocol.md']
    with zipfile.ZipFile(OUT/'JPEG_probability_99Q.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(OUT/name,name)
    dump(OUT/'completed.json',dict(utc=utc(),points=1485,images=9600,new_inference=total,cached_JPEG=4752000-total,
        datasets=stats,files={n:sha(OUT/n) for n in files+['JPEG_probability_99Q.zip']}))
    print(utc(),'COMPLETE',total,flush=True)
if __name__=='__main__':
    for file,h in metadata(OUT/'render_lock.json')['files'].items():verified(OUT/file,h)
    main()
