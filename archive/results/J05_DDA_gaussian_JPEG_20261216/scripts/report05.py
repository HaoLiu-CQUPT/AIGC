"""Report paired changes and frozen operating points on the server."""
from run05 import DETS, QS, OUT, CFG, NATIVE, ALIGNED, OLD, sha, metadata, verified, sigmoid, np
from statistics_r21 import classify_metrics, COUNTS, RATES
import pandas as pd
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def summary(v):
    low, mid, high = np.percentile(v,[25,50,75])
    return dict(mean=v.mean(), median=mid, p25=low, p75=high, up=(v>0).mean(),
                down=(v<0).mean(), abs_mean=np.abs(v).mean())


def collect():
    trend, scores, gaps = [], [], []
    fingerprints = set()
    for d in DETS:
        receipt = metadata(OUT/(d+'.json'))
        fingerprints.add(receipt['paired'])
        a = np.load(verified(OUT/(d+'.npz'),receipt['sha256']))
        assert a['q'].tolist()==QS and a['seeds'].tolist()==CFG['seeds']
        y, g = a['y'], a['group']
        real, fake = [np.flatnonzero(y==i)[np.argsort(g[y==i])] for i in (0,1)]
        assert np.array_equal(g[real],g[fake])
        def add(method,z,seed=0):
            scores.append(dict(detector=d, method=method, seed=seed, **classify_metrics(y,z)))
        add(NATIVE,a['native'])
        add(ALIGNED,a['raw'][:,0])
        for seed, z in zip(CFG['seeds'],a['old']):
            add(OLD,z,seed)
        for arm in ['raw','blur']:
            for j,q in enumerate(QS):
                add(f'{arm}_{q}',a[arm][:,j])
        for scale,fn in [('logit',lambda z:z.astype(float)),('p_fake',sigmoid)]:
            r,b = fn(a['raw']),fn(a['blur'])
            for j,q in enumerate(QS):
                direct = r[:,j]-r[:,0]
                after = b[:,j]-b[:,0]
                effects = dict(direct=direct,after_blur=after,interaction=after-direct,
                    total=b[:,j]-r[:,0],blur_at_q=b[:,j]-r[:,j],raw_score=r[:,j],blur_score=b[:,j])
                for effect,v in effects.items():
                    base = dict(detector=d,scale=scale,effect=effect,q=q)
                    for label,ix in enumerate([real,fake]):
                        trend.append(dict(**base,label=label,N=len(ix),**summary(v[ix])))
                    diff = v[fake]-v[real]
                    se = diff.std(ddof=1)/np.sqrt(len(diff))
                    gaps.append(dict(**base,pairs=len(real),**summary(diff),lo=diff.mean()-1.96*se,hi=diff.mean()+1.96*se))
    assert len(fingerprints)==1
    by_seed = pd.DataFrame(scores)
    by_seed.to_csv(OUT/'metrics_per_seed.csv',index=False)
    data = by_seed.groupby(['detector','method'])[list(COUNTS+RATES)].mean()
    data.to_csv(OUT/'metrics_mean.csv')
    contrasts = []
    for (d,m),row in data.iterrows():
        for ref in (NATIVE,ALIGNED,OLD):
            contrasts.append(dict(detector=d,method=m,reference=ref,**(row-data.loc[(d,ref)]).to_dict()))
    pd.DataFrame(contrasts).to_csv(OUT/'deltas_mean.csv',index=False)
    by_seed = by_seed.set_index(['detector','method','seed'])
    contrasts = []
    for (d,m,s),row in by_seed.iterrows():
        for ref in (NATIVE,ALIGNED,OLD):
            for t in (([s] if s else CFG['seeds']) if ref==OLD else [0]):
                contrasts.append(dict(detector=d,method=m,seed=s,reference=ref,ref_seed=t,**(row-by_seed.loc[(d,ref,t)]).to_dict()))
    pd.DataFrame(contrasts).to_csv(OUT/'deltas_per_seed.csv',index=False)
    pd.DataFrame(gaps).to_csv(OUT/'paired_fake_minus_real.csv',index=False)
    trends = pd.DataFrame(trend)
    trends.to_csv(OUT/'trends.csv',index=False)
    history = 'historical_r05_dev_fpr5.csv'
    origin = OUT.with_name('R38_JPEG_transfer_raw_control_20261214')/history
    if not origin.exists():
        origin = OUT.with_name('R37_R29_per_detector_d_20261214')/history
    shutil.copyfile(origin,OUT/history)
    return trends


def plot(data):
    fig, axes = plt.subplots(2, len(DETS), figsize=(19,7.5), sharex=True)
    for col,(d,title) in enumerate(DETS.items()):
        for row,scale in enumerate(['logit','p_fake']):
            ax = axes[row,col]
            sub = data[(data.detector==d)&(data.scale==scale)]
            ax.axhline(0,color='#8591a0',linewidth=1)
            for lab,color in enumerate(['#087E88','#CA492A']):
                for effect,style in [('after_blur','-'),('direct','--')]:
                    v = sub[(sub.label==lab)&(sub.effect==effect)]
                    assert v.q.tolist()==QS
                    name = ('Real' if lab==0 else 'Fake') + ('  |  Gaussian then JPEG' if style=='-' else '  |  JPEG only')
                    ax.plot(range(len(QS)),v['median'] if not row else 100*v['mean'],style,color=color,
                            marker='o' if style=='-' else None,ms=3,lw=2 if style=='-' else 1.5,label=name)
            if not row:
                ax.set_title(title,fontsize=14,fontweight='bold',pad=10)
            if not col:
                ax.set_ylabel('Median change in fake logit' if not row else 'Mean change in fake probability (pp)')
            ax.set_xticks([0,1,4,8,12],['Ref','95','80','60','40'])
            ax.grid(axis='y',alpha=.18)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('DDA  /  COCO-SD-2 validation     •     2,500 real + 2,500 fake     •     Gaussian σ = 1 px',fontsize=17,y=.98)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
    fig.text(.5,.025,'JPEG quality  →  stronger compression     |     Each curve starts from its own reference (blurred or original), before JPEG.',ha='center',fontsize=12)
    fig.tight_layout(rect=(0,.06,1,.88))
    for ext in ['png','svg']:
        fig.savefig(OUT/('response.'+ext),dpi=165)
    plt.close(fig)


if __name__=='__main__':
    plot(collect())
