from base38 import *
import torch, multiprocessing as mp, pandas as pd
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from data import scaler_for
from development import grouped_batches
from selection import AdaptiveConv,supervised_contrast
from statistics_r21 import classify_metrics
from external_sources import R29
DETS=['univfd','rine4']
ARMS=['linear','mlp','null']
def model(d,arm):
    dim=CFG['detectors'][d]
    if arm=='null':return AdaptiveConv(dim,'fixed')
    if arm=='linear':return nn.Linear(dim,1)
    return nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
def coordinates(d):
    pilot=metadata(R29/'pilot'/d/'result.json')
    return 75-torch.tensor(pilot['qualities'])
def predict(net,x,picks):
    if isinstance(net,AdaptiveConv):
        return net.classify(x,x[:,None,:].expand(-1,8,-1),picks.expand(len(x),-1))
    return net(x).flatten(),None
def assess(net,x,y,ids,picks):
    net.eval()
    z=[];loss=0.
    with torch.inference_mode():
        for j in range(0,len(ids),512):
            ix=ids[j:j+512]
            logits,rel=predict(net,x[ix],picks)
            z.append(logits.numpy())
            if rel is not None:loss+=float(supervised_contrast(rel,y[ix]))*len(ix)
    v=np.concatenate(z)
    labels=y[ids].numpy().astype(int)
    return dict(**classify_metrics(labels,v),BCE=float(np.mean(np.logaddexp(0,v)-labels*v)),SupCon=loss/len(ids)),v
def fit(d,arm,seed,data):
    start=time.monotonic()
    name=f'{d}_{arm}_{seed}'
    out=OUT/'tasks'/name
    out.mkdir(exist_ok=True,parents=True)
    if (out/'result.json').exists():return
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,y,train,val,groups,manifest=data
    x=x[arm=='null']
    net=model(d,arm)
    picks=coordinates(d)
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    best=(-1,-np.inf);stale=steps=0;hist=[]
    for epoch in range(1,501):
        tick=time.monotonic()
        net.train()
        weight=.1*min(1,(epoch-1)/30) if arm=='null' else 0.
        total=np.zeros(3);n=0
        for batch in grouped_batches(train,groups,rng):
            ix=torch.tensor(batch)
            opt.zero_grad(set_to_none=True)
            z,rel=predict(net,x[ix],picks)
            main=bce(z,y[ix])
            con=supervised_contrast(rel,y[ix]) if rel is not None else torch.zeros(())
            loss=main+weight*con
            loss.backward()
            opt.step()
            steps+=1;n+=len(ix)
            total+=np.array([main.item(),con.item(),loss.item()])*len(ix)
        assert n==50000 and np.isfinite(total).all()
        tr,_=assess(net,x,y,train,picks)
        va,v=assess(net,x,y,val,picks)
        rank=(va['TN']+va['TP'],-va['BCE'])
        stale=0 if rank[0]>best[0] else stale+1
        if rank>best:
            best=rank;chosen=epoch
            torch.save(net.state_dict(),out/'model.pt')
            np.savez(out/'validation.npz',score=v,index=val,label=y[val].numpy().astype(int))
        hist.append(dict(detector=d,arm=arm,seed=seed,epoch=epoch,steps=steps,bad_epochs=stale,weight=weight,seconds=time.monotonic()-tick,
            batch_BCE=total[0]/n,batch_SupCon=total[1]/n,batch_loss=total[2]/n,
            **{f'{k}_{m}':a for k,row in [('train',tr),('val',va)] for m,a in dict(**row,loss=row['BCE']+weight*row['SupCon']).items()}))
        pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        if epoch%10==0:print(name,epoch,chosen,va['BACC'],round(time.monotonic()-start,1),flush=True)
        if stale>=30:break
    dump(out/'result.json',dict(detector=d,arm=arm,seed=seed,selected_epoch=chosen,executed_epochs=epoch,steps=steps,early_stopped=stale>=30,
        seconds=time.monotonic()-start,parameters=sum(p.numel() for p in net.parameters()),train_images=len(train),val_images=len(val),
        train_groups=24996,val_groups=2500,manifest=manifest,model=sha(out/'model.pt'),validation=sha(out/'validation.npz'),history=sha(out/'history.csv')))
def setup(d):
    from sklearn.preprocessing import StandardScaler
    r,valid,h,folder,rec=dataset_inputs(d,DA)
    verified(folder/'features.npy',rec['features_sha256'])
    assert valid.all()
    train,val=[np.flatnonzero([a['role']==role for a in r]) for role in ('train','validation')]
    g=[a['content_group'] for a in r]
    a,b=[set(g[i] for i in ix) for ix in (train,val)]
    assert (len(a),len(b))==(24996,2500) and a.isdisjoint(b)
    y=np.array([a['label'] for a in r])
    assert np.bincount(y[train]).tolist()==[25000]*2 and np.bincount(y[val]).tolist()==[2500]*2
    raw=h[:,0].copy()
    ss=StandardScaler().fit(raw[train])
    np.savez(OUT/f'scaler_{d}.npz',mean=ss.mean_,scale=ss.scale_)
    z=original_logits(folder,len(r))[val]
    dump(OUT/f'scale_{d}.json',dict(sigma=float(z.astype(float).std()),sha256=sha(OUT/f'scaler_{d}.npz')))
    return [torch.from_numpy(s.transform(raw).astype('float32')) for s in (ss,scaler_for(d))],torch.tensor(y,dtype=torch.float32),train,val,g,rec['manifest_sha256']
def main():
    check('heads')
    torch.set_num_threads(1)
    ctx=mp.get_context('fork')
    jobs=[]
    for d in DETS:
        data=setup(d)
        for arm in ARMS:
            for seed in SEEDS:
                job=ctx.Process(target=fit,args=(d,arm,seed,data))
                job.start();jobs.append(job)
    while any(j.is_alive() for j in jobs):
        dump(OUT/'train_status.json',dict(stage='TRAINING',utc=utc(),complete=len(list(OUT.glob('tasks/*/result.json')))))
        time.sleep(6)
    assert all(j.exitcode==0 for j in jobs)
    catalog=[metadata(p) for p in sorted(OUT.glob('tasks/*/result.json'))]
    assert len(catalog)==18
    dump(OUT/'freeze.json',dict(utc=utc(),catalog=catalog))
    dump(OUT/'train_status.json',dict(stage='FROZEN',utc=utc(),complete=18))
if __name__=='__main__':main()
