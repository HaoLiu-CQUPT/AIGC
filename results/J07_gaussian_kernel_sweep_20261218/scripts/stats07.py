from score07 import *
from statistics_r21 import cells,COUNTS,RATES
import pandas as pd

names={'dda':'DDA','univfd':'UnivFD','rine4':'RINE','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}
sets={'AIGCDetectBenchmark':slice(0,6800),'DDA':slice(6800,None)}
old='R05_full_framework'
kernels=[3,5,7,9]
def summarize(size):
    P=folder(size)
    P.mkdir(exist_ok=True)
    a=np.load(verified(J/'refs.npz','6e3f7e62f31dcb33e09c1f2a22ca066b13f659e3f936bb97a0d8b3209972bb29'))
    baseline=np.load(verified(J/'paired_scores.npz','a88cd04f25ac23b5661461524258943585ea1b0693b6ac5cfb2e387e99a05c4f'))
    assert np.array_equal(a['id'],baseline['id']) and baseline['q'].tolist()==Q
    assert a['q'].tolist()==Q and a['seeds'].tolist()==CFG['seeds']
    ids=a['id']
    assert np.array_equal(ids,[r['id'] for r in getrows()])
    out={};tr=[];matches=[];metrics=[];paired=[]
    for d,name in names.items():
        if size==7:z=baseline[d]
        else:
            parts=[]
            for b in range(blocks):
                t=K.index(size)*blocks+b
                r=metadata(part(d)/f'{t}.json')
                assert r['k']==size and r['block']==b and r['detector']==d
                parts.append(np.load(verified(part(d)/f'{t}.npy',r['sha256'])))
            z=np.concatenate(parts)
        assert z.shape==(N,2,6) and np.isfinite(z).all()
        out[d]=z
        for ds,ix in sets.items():
            labs=a['y'][ix];gen=a['generator'][ix]
            assert len(set(gen))==(17 if ds!='DDA' else 1)
            for g in set(gen):
                assert (np.bincount(labs[gen==g])==(200 if ds!='DDA' else 2500)).all()
            orig=a[d+'_raw'][ix].astype(float)
            gz=z[ix,0].astype(float)
            vz=z[ix,1].astype(float)
            scores={'raw':orig,'G':gz,'GV':vz}
            met={('native_full',0):a[d+'_native'][ix]}
            for seed,v in zip(CFG['seeds'],a[d+'_old']):met[old,seed]=v[ix]
            for key,values in scores.items():
                for j,q in enumerate(Q):met[f'{key}_{q}',0]=values[:,j]
            for (method,s),vec in met.items():
                result=cells(labs,vec,gen)
                for group,row in result.items():
                    if group!='MACRO':
                        tn,fp,fn,tp=[row[c] for c in ['TN','FP','FN','TP']]
                        assert tn+fp==fn+tp and np.isclose(row['ACC'],row['BACC'])
                        assert row['N']==tn+fp+fn+tp
                    metrics.append(dict(dataset=ds,detector=name,method=method,seed=s,group=group,**row))
            diffs={k:v-v[:,:1] for k,v in scores.items()}
            for group,sel in [('ALL',np.ones(len(labs),bool))]+[(g,gen==g) for g in sorted(set(gen))]:
                med={}
                for key,arr in diffs.items():
                    for l,mask in [('real',labs==0),('fake',labs==1),('all',np.ones(len(labs),bool))]:
                        v=arr[mask&sel]
                        lo,mid,hi=np.percentile(v,[25,50,75],axis=0)
                        med[key,l]=mid
                        for j,q in enumerate(Q):
                            tr.append(dict(dataset=ds,detector=name,group=group,branch=key,source=l,n=len(v),q=q,
                                p25=lo[j],median=mid[j],p75=hi[j],mean=v[:,j].mean(),up=(v[:,j]>0).mean(),down=(v[:,j]<0).mean()))
                for branch in ('G','GV'):
                    for realfake in ['real','fake']:
                        line=med[branch,'all'];ref=med['raw',realfake]
                        matches.append(dict(dataset=ds,detector=name,group=group,branch=branch,reference=realfake,
                            same_sign=int((np.sign(line[1:])==np.sign(ref[1:])).sum()),
                            same_step=int((np.sign(np.diff(line))==np.sign(np.diff(ref))).sum()),
                            MAE=float(np.mean(np.abs(line[1:]-ref[1:]))),Q40=line[-1],reference_Q40=ref[-1]))
                for branch,base in [('GV','G'),('G','raw'),('GV','raw')]:
                    for l,mask in [('real',labs==0),('fake',labs==1),('all',np.ones(len(labs),bool))]:
                        v=(diffs[branch]-diffs[base])[mask&sel]
                        for j,q in enumerate(Q[1:],1):
                            vals=v[:,j]
                            paired.append(dict(dataset=ds,detector=name,group=group,comparison=branch+'-'+base,source=l,n=len(vals),
                                q=q,median=np.median(vals),mean=vals.mean(),positive=(vals>0).mean(),negative=(vals<0).mean()))
            print(ds,d,'ok',flush=True)
    np.savez_compressed(P/'paired_scores.npz',**out,id=ids,q=Q)
    for key,rows in [('curves',tr),('similarity',matches),('paired_delta_z',paired)]:
        pd.DataFrame(rows).to_csv(P/(key+'.csv'),index=False)
    f=pd.DataFrame(metrics)
    keys=['dataset','detector','group']
    cols=list(COUNTS+RATES)
    mean=f.groupby(keys+['method'],as_index=False)[cols].mean()
    f.to_csv(P/'metrics_per_seed.csv',index=False)
    mean.to_csv(P/'metrics_mean.csv',index=False)
    for table,suffix in [(mean,'mean'),(f,'per_seed')]:
        differences=[]
        for ref in ('native_full','raw_0',old):
            base=table[table.method==ref]
            v=table.merge(base,on=keys,suffixes=('','_ref'))
            if suffix=='per_seed' and ref==old:
                v=v[(v.seed==0)|(v.seed==v.seed_ref)].copy()
            for c in cols:v[c]=v[c]-v[c+'_ref']
            differences.append(v[keys+['method','method_ref']+(['seed','seed_ref'] if suffix=='per_seed' else [])+cols])
        pd.concat(differences).to_csv(P/('deltas_'+suffix+'.csv'),index=False)
    dump(P/'stats_done.json',dict(n=N,excluded=0,metrics=len(f),curves=len(tr),utc=utc()))

def collect():
    import shutil
    for k in kernels:
        summarize(k)
    for f in ['metrics_mean','metrics_per_seed','deltas_mean','deltas_per_seed','similarity','paired_delta_z','curves']:
        frames=[]
        for k in kernels:
            a=pd.read_csv(folder(k)/(f+'.csv'))
            if k==7:
                hist=pd.read_csv(verified(J/(f+'.csv'),metadata(J/'verified.json')['files'][f+'.csv']))
                pd.testing.assert_frame_equal(a,hist,rtol=1e-8,atol=1e-9)
            a.insert(0,'kernel',k)
            frames.append(a)
        allrows=pd.concat(frames,ignore_index=True)
        allrows.to_csv(OUT/(f+'.csv'),index=False)
        if f=='metrics_mean':
            keys=['dataset','detector','group','method']
            cols=list(COUNTS+RATES)
            base=allrows[allrows.kernel==7].set_index(keys)[cols]
            changes=[]
            for k,df in allrows.groupby('kernel'):
                delta=df.set_index(keys)[cols]-base
                changes.append(delta.reset_index().assign(kernel=k))
            pd.concat(changes).to_csv(OUT/'metrics_change_from_7.csv',index=False)
    file='historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(J/file,metadata(J/'verified.json')['files'][file]),OUT/file)
    rows=[]; perimage=[]
    base=np.load(folder(7)/'paired_scores.npz')
    labels=np.load(J/'refs.npz')['y']
    for k in kernels:
        scores=np.load(folder(k)/'paired_scores.npz')
        assert np.array_equal(base['id'],scores['id'])
        for d,name in names.items():
            for ds,ix in sets.items():
                x=scores[d][ix].astype(float)
                h=base[d][ix].astype(float)
                x-=x[:,:,:1].copy(); h-=h[:,:,:1].copy()
                for l,mask in [('all',np.ones(len(x),bool)),('real',labels[ix]==0),('fake',labels[ix]==1)]:
                    for j,q in enumerate(Q[1:],1):
                        g=x[mask,0,j]; gv=x[mask,1,j]
                        meta=dict(kernel=k,dataset=ds,detector=name,source=l,q=q,n=len(g))
                        rows.append(dict(**meta,G=np.median(g),GV=np.median(gv),median_gap=np.median(g)-np.median(gv),
                            median_paired_gap=np.median(g-gv),fraction_G_above_GV=np.mean(g>gv),
                            fraction_G_positive_GV_negative=np.mean((g>0)&(gv<0))))
                        for i,b in enumerate(['G','GV']):
                            prior=h[mask,i,j];curr=x[mask,i,j];delta=curr-prior
                            perimage.append(dict(**meta,branch=b,delta_medians=np.median(curr)-np.median(prior),
                                median_paired_delta=np.median(delta),median_abs_delta=np.median(abs(delta)),
                                mean_abs_delta=np.mean(abs(delta)),same_sign=np.mean(np.sign(prior)==np.sign(curr))))
    pd.DataFrame(rows).to_csv(OUT/'branch_gap.csv',index=False)
    pd.DataFrame(perimage).to_csv(OUT/'paired_change_from_7.csv',index=False)
    dump(OUT/'stats_done.json',dict(n=N,kernels=kernels,excluded=0,reference_reproduced=True,utc=utc()))
if __name__=='__main__':
    while not (OUT/'score_done.json').exists():
        for stage in ('vae','score'):
            status=OUT/(stage+'_status.json')
            if status.exists():assert not metadata(status)['failed']
        time.sleep(12)
    collect()
