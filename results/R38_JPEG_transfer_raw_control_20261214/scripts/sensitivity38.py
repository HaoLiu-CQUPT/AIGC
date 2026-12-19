"""Post-hoc tighter-matching sensitivity analysis, no model or quality selection."""
from base38 import *
from trend38 import match,sample,pd,ci
def main():
    check('sensitivity')
    initial=pd.read_csv(OUT/'matched.csv')
    results=[]
    for ds in DS:
        for d in DISPLAY:
            rows,data=sample(ds,d)
            y=np.array([x['label'] for x in rows])
            g=np.array([x.get('generator','')+'/'+x.get('subset','') for x in rows])
            stem=np.array([Path(x['member']).stem for x in rows])
            z=data['z'].astype(float)
            delta=z-z[:,:1]
            old=initial[(initial.ds==ds)&(initial.d==d)&(initial.group=='ALL')]
            sd=old.sigma.iloc[0]
            for tol in (.1,.05,.02):
                a,b=match(y,z[:,0],g,tol*sd).T
                diff=delta[a]-delta[b]
                k,limits=ci(diff,a,b,stem)
                for j,q in enumerate(Q):
                    v=diff[:,j]
                    win=((v>0)+.5*(v==0)).mean()
                    if tol==.1:
                        target=old[old.q==q].iloc[0]
                        assert len(a)==target.pairs and np.isclose(win,target.win)
                    results.append(dict(ds=ds,d=d,tol=tol,q=q,pairs=len(a),coverage=2*len(a)/len(y),clusters=k,
                        signed_initial_bias=((z[a,0]-z[b,0])/sd).mean(),mean_abs_initial_gap=(abs(z[a,0]-z[b,0])/sd).mean(),
                        real_median=np.median(delta[a,j]),fake_median=np.median(delta[b,j]),win=win,lo=limits[0,6+j],hi=limits[1,6+j]))
    df=pd.DataFrame(results)
    df.to_csv(OUT/'sensitivity.csv',index=False)
    print(df[df.q==40][['ds','d','tol','pairs','signed_initial_bias','win','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':main()
