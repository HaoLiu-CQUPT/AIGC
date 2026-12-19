"""Render existing server summaries only. No fitting, scoring or score matching."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
J01 = OUT.parent/'J01_jpeg_quality_trajectory_20261026'
J02 = OUT.parent/'J02_clip_response_followup_20261130'
R38 = OUT.parent/'R38_JPEG_transfer_raw_control_20261214'
SAMPLES = {
    'AIGCDetectBenchmark': (6800,152581,'17 个生成器，每个生成器抽取 200 张真图和 200 张假图。'),
    'AIGI-Now': (1800,21912,'9 个生成器，每个生成器的 pixel 和 semantic 子集各抽取 50 张真图和 50 张假图。'),
    'Chameleon': (1000,26009,'按真假类别分层抽样，每类 500 张。'),
}
DETS = dict(dda='DDA',univfd='UnivFD',rine4='RINE',fatformer='FatFormer',c2pclip='C2P-CLIP')
Q = (0,95,90,80,60,40)
COLORS = ['#176BB2','#D75928']
INK = '#142337'
MUTED = '#415771'

def js(path):
    return json.loads(path.read_text(encoding='utf-8'))

def rows(path,checksum=None):
    if checksum:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==checksum, path
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def inputs():
    follow = js(J02/'completion.json')
    assert follow['j01_sample_manifest_sha256']==js(J01/'sample_lock.json')['sha256']
    assert follow['exact_source_and_aligned_pixel_hash_matches']==follow['external']==6800
    assert follow['excluded']==0 and follow['r08_manifests']['external_images']==152581
    paths={r['path']:r['sha256'] for r in rows(J01/'artifact_sha256.csv')}
    result={}
    def put(ds,det,r):
        key=(ds,det,int(r['label']),int(r['q']))
        assert key not in result
        assert int(float(r.get('N',r.get('n'))))*2==SAMPLES[ds][0]
        lo,mid,hi=[float(r[k]) for k in ('p25','median','p75')]
        assert lo<=mid<=hi and (key[-1]!=0 or lo==mid==hi==0)
        result[key]=(lo,mid,hi)
    for r in rows(J01/'trajectory_distribution.csv',paths['trajectory_distribution.csv']):
        if (r['split'],r['generator'],r['signal'])==('external','ALL','delta_z') and r['detector'] in DETS:
            put('AIGCDetectBenchmark',r['detector'],r)
    for r in rows(J02/'trajectory.csv',follow['files']['trajectory.csv']):
        if r['generator']=='ALL':
            put('AIGCDetectBenchmark',{'FatFormer':'fatformer','C2P-CLIP':'c2pclip'}[r['detector']],r)
    for r in rows(R38/'trajectory.csv',js(R38/'completed.json')['sha256']['trajectory.csv']):
        if r['view']=='raw' and r['group']=='ALL':
            put({'aiginow':'AIGI-Now','chameleon':'Chameleon'}[r['ds']],r['d'],r)
    assert set(result)=={(s,d,y,q) for s in SAMPLES for d in DETS for y in [0,1] for q in Q}
    return result

def panel(ax,ds,d,values):
    ax.set_title(DETS[d],pad=9,fontsize=13,weight='bold',color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='y',linewidth=.65,color='#E3E9F0')
    ax.axhline(0,color='#6F8196',linestyle=':',linewidth=1,zorder=1)
    for y,c in enumerate(COLORS):
        lo,mid,hi=zip(*(values[ds,d,y,q] for q in Q))
        ax.fill_between(range(6),lo,hi,color=c,alpha=.14,lw=.9,zorder=2)
        ax.plot(range(6),mid,color=c,lw=2,marker='o',ms=4.7,mec='white',mew=.3,zorder=3)
    ax.set_xticks(range(6),['原图','95','90','80','60','40'])
    ax.tick_params(axis='x',length=3,pad=5)
    ax.tick_params(axis='y',length=2,pad=4)
    ax.set_xlim(-.26,5.28)
    ax.margins(y=.075)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,1.5,2,2.5,3,4,5,6,8,10]))
    if d=='dda':
        ax.set_ylabel('判假分数变化  Δz',labelpad=6,fontsize=11)

def legend(fig):
    lines=[Line2D([],[],lw=2.3,marker='o',color=c,label=l,ms=5.4) for c,l in zip(COLORS,['真图','假图'])]
    fig.legend(handles=lines,ncol=2,frameon=False,fontsize=12.5,loc='upper right',
               bbox_to_anchor=(.984,.984),handletextpad=.6,columnspacing=1.7,handlelength=2.1)

def render():
    values=inputs()
    font=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','SimHei'] if x in {f.name for f in font_manager.fontManager.ttflist})
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'axes.spines.right':False,
        'axes.spines.top':False,'font.size':10,'axes.edgecolor':'#66788A','axes.linewidth':.85,
        'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,
        'svg.fonttype':'path','svg.hashsalt':'jpeg-response-20261215'})
    files=[]
    with (OUT/'plot_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','detector','label','view','images','p25_delta_z','median_delta_z','p75_delta_z'])
        for ds,(n,total,note) in SAMPLES.items():
            for det,name in DETS.items():
                for y in [0,1]:
                    for q in Q:
                        w.writerow([ds,name,y,'Q'+str(q) if q else 'original',n//2,*values[ds,det,y,q]])
    for ds,(n,total,note) in SAMPLES.items():
        fig,axes=plt.subplots(1,5,figsize=(16,4.18))
        fig.subplots_adjust(left=.062,right=.984,bottom=.213,top=.682,wspace=.29)
        fig.text(.02,.912,ds+'  /  JPEG 压缩后，原分类头的判假分数如何变化？',fontsize=17,weight='bold')
        legend(fig)
        fig.text(.02,.808,f'抽样 {n:,} 张（真图 {n//2:,} 张，假图 {n//2:,} 张）  ·  历史有效样本 {total:,} 张',fontsize=11.7,color=MUTED)
        fig.text(.981,.808,'实线为中位数，阴影为第 25 至第 75 百分位。',fontsize=11.4,ha='right',color=MUTED)
        for ax,d in zip(axes,DETS):
            panel(ax,ds,d,values)
        fig.text(.5,.045,'横轴为 JPEG 质量，向右压缩增强。Δz 为压缩后相对原图的判假 logit 变化，正值表示更倾向于判假。各子图纵轴刻度不同。',color=MUTED,fontsize=10.5,ha='center')
        for ext in ['png','svg']:
            path=OUT/(ds+'.'+ext)
            fig.savefig(path,dpi=200,facecolor='white')
            files.append(path)
        fig.savefig(OUT/(ds+'_preview.png'),dpi=95)
        plt.close(fig)
    with zipfile.ZipFile(OUT/'JPEG_response.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in files+[OUT/'plot_data.csv',OUT/'README.md']:
            z.write(path,path.name)
    print('Checked all',len(values),'points and exported',len(files),'figures.')

if __name__=='__main__':
    render()
