from base38 import *
import pandas as pd,bisect
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
def sample(ds,d):
    p=OUT/f'{ds}_{d}.npz'
    data=np.load(verified(p,metadata(p.with_suffix('.json'))['sha256']))
    src=metadata(verified(OUT/'samples.json',metadata(OUT/'sample_lock.json')['sha256']))[ds]['rows']
    assert len(src)==len(data['index']) and np.all(np.diff(data['index'])>0)
    return src,data
def match(y,z,g,limit):
    pairs=[]
    for group in sorted(set(g)):
        real=sorted((z[k],k) for k in np.flatnonzero((g==group)&(y==0)))
        for f,i in sorted((z[k],k) for k in np.flatnonzero((g==group)&(y==1))):
            j=bisect.bisect_left(real,(f,-1))
            near=[k for k in (j-1,j) if 0<=k<len(real)]
            if not near:continue
            best=min(near,key=lambda k:(abs(real[k][0]-f),real[k][1]))
            if abs(real[best][0]-f)<=limit:pairs.append((real.pop(best)[1],i))
    return np.array(pairs)
def ci(diff,a,b,components):
    parent={k:k for k in components}
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,j in zip(a,b):parent[root(components[i])]=root(components[j])
    _,group=np.unique([root(components[i]) for i in a],return_inverse=True)
    n=group.max()+1
    values=np.column_stack([np.ones(len(a)),diff,(diff>0)+.5*(diff==0)])
    v=np.zeros((n,values.shape[1]))
    np.add.at(v,group,values)
    rng=np.random.default_rng(20261214)
    draws=rng.multinomial(n,np.ones(n)/n,size=2000)@v
    return n,np.quantile(draws[:,1:]/draws[:,:1],[.025,.975],axis=0)
def analyze(ds,d,curves,tests,matches):
    r,data=sample(ds,d)
    labels=np.array([v['label'] for v in r])
    gen=np.array([v.get('generator','unknown') for v in r])
    subset=np.array([v.get('subset','unspecified') for v in r])
    g=np.array([a+'/'+b for a,b in zip(gen,subset)])
    components=np.array([Path(v['member']).stem for v in r])
    scores=data['z'].astype(float)
    delta=scores-scores[:,:1]
    rows,_,_,folder,_=dataset_inputs(d,DA)
    val=np.flatnonzero([v['role']=='validation' for v in rows])
    sigma=original_logits(folder,len(rows))[val].astype(float).std()
    a,b=match(labels,scores[:,0],g,.1*sigma).T
    for i,j in zip(a,b):
        matches.append(dict(ds=ds,d=d,group=g[i],real=r[i]['id'],fake=r[j]['id'],z_real=scores[i,0],z_fake=scores[j,0],distance_sigma=abs(scores[i,0]-scores[j,0])/sigma))
    masks={'ALL':np.ones(len(r),bool)}
    if ds=='aiginow':
        masks.update({k:gen==k for k in set(gen)})
        masks.update({k:subset==k for k in set(subset)})
        masks.update({k:g==k for k in set(g)})
    for group,mask in masks.items():
        ix=mask[a]
        assert np.array_equal(ix,mask[b])
        u,v=a[ix],b[ix]
        common=dict(ds=ds,d=d,group=group)
        for view,ids in [('raw',np.flatnonzero(mask)),('matched',np.r_[u,v])]:
            for y in (0,1):
                values=delta[ids[labels[ids]==y]]
                if len(values)==0:continue
                for j,q in enumerate(Q):
                    w=values[:,j]
                    curves.append(dict(**common,view=view,label=y,q=q,n=len(w),median=np.median(w),p25=np.quantile(w,.25),p75=np.quantile(w,.75),mean=w.mean(),fraction_positive=(w>0).mean()))
        if not len(u):continue
        diff=delta[u]-delta[v]
        clusters,limits=ci(diff,u,v,components)
        for j,q in enumerate(Q):
            di=diff[:,j]
            gap=np.abs(scores[u,0]-scores[v,0])/sigma
            tests.append(dict(**common,q=q,pairs=len(u),clusters=clusters,eligible=len(u)>=20,coverage=2*len(u)/mask.sum(),sigma=sigma,max_gap=gap.max(),mean_gap=gap.mean(),
              win=((di>0)+.5*(di==0)).mean(),win_low=limits[0,j+6],win_high=limits[1,j+6],mean_gap_delta=di.mean(),low=limits[0,j],high=limits[1,j]))
    print(ds,d,len(a),[(np.round(np.median(delta[labels==y],axis=0),3)).tolist() for y in (0,1)],flush=True)
def figure(df,ds):
    name='AIGI-Now' if ds=='aiginow' else 'Chameleon'
    fig,ax=plt.subplots(2,5,figsize=(16,6.4),sharex=True)
    fig.subplots_adjust(left=.06,right=.986,wspace=.28,hspace=.37,bottom=.18,top=.82)
    fig.text(.025,.94,name+'   /   JPEG 压缩后，原分类头的判假分数如何变化？',fontsize=18,weight='bold')
    fig.text(.025,.882,'上排为全部抽样， 下排为原图判假分数相近的真假配对。实线为中位数，阴影为样本中间 50% 的范围。',color='#42556a',fontsize=12)
    for j,(d,title) in enumerate(DISPLAY.items()):
        for i,view in enumerate(['raw','matched']):
            sub=df[(df.ds==ds)&(df.d==d)&(df.group=='ALL')&(df.view==view)]
            p=ax[i,j];p.axhline(0,ls=':',lw=1,color='#69798a')
            for y,c,t in [(0,'#1869AC','真图'),(1,'#D15B2D','假图')]:
                vals=sub[sub.label==y].set_index('q').loc[Q]
                p.plot(range(6),vals['median'].values,marker='o',ms=4,lw=2,color=c,label=t)
                p.fill_between(np.arange(6),vals.p25.values,vals.p75.values,color=c,alpha=.14)
            p.set_title(title if not i else f'{int(vals.n.iloc[0])} 对',fontsize=13)
            p.grid(axis='y',alpha=.15)
            p.set_xticks(range(6));p.set_xticklabels(['原图','95','90','80','60','40'])
            if j==0:p.set_ylabel(('全部' if i==0 else '配对')+'   Δz')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.99,.985),ncol=2,frameon=False,fontsize=13)
    fig.text(.5,.05,'横轴为 JPEG 质量，向右压缩增强。纵轴为相对原图的判假 logit 变化，正值表示更倾向判假。各图纵轴尺度不同。',ha='center',color='#42556a')
    fig.savefig(OUT/(ds+'.png'),dpi=145)
    plt.close(fig)
if __name__=='__main__':
    check('trend')
    curves=[];tests=[];matched=[]
    for ds in DS:
        for d in DISPLAY:
            while not (OUT/f'{ds}_{d}.json').exists():time.sleep(5)
            analyze(ds,d,curves,tests,matched)
        frame=pd.DataFrame(curves)
        figure(frame,ds)
    macro=frame[(frame.ds=='aiginow')&(~frame.group.isin(['ALL','pixel','semantic']))&(~frame.group.str.contains('/'))].groupby(['ds','d','view','label','q'],as_index=False).mean(numeric_only=True)
    macro['group']='MACRO'
    pd.concat([frame,macro]).to_csv(OUT/'trajectory.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'matched.csv',index=False)
    pd.DataFrame(matched).to_csv(OUT/'pairs.csv',index=False)
    dump(OUT/'trend_complete.json',dict(rows=len(curves),pairs=len(matched),utc=utc()))
