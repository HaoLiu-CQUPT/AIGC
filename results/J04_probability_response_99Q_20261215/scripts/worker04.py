from inputs04 import *
import fcntl,traceback
from torch.utils.data import DataLoader

STRIDE=80
def parts(d):
    for ds,n in DS.items():
        for i in range(0,n,STRIDE):
            yield ds,i,min(n,i+STRIDE),OUT/'parts'/d/f'{ds}_{i:05d}'
def missing(ds):
    return [q for q in range(99,0,-1) if q not in (Q12 if ds=='a01' else Q5)]
def pending(d):
    for ds,i,end,path in parts(d):
        if path.with_suffix('.json').exists():continue
        f=path.with_suffix('.pid')
        if f.exists() and (Path('/proc')/f.read_text().strip()).is_dir():continue
        yield ds,i,end,path
def stream(d):
    while True:
        with (OUT/'claim.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            job=next(pending(d),None)
            if job is None:return
            ds,i,end,path=job
            path.with_suffix('.pid').write_text(str(os.getpid()))
        for k in range(i,end):yield ds,k
class Views:
    def __init__(self,r,tf):
        self.r=r;self.tf=tf
    def __getitem__(self,key):
        ds,k=key
        x=image(ds,self.r[ds][k])
        views=[self.tf(compress(x,q)[0]) for q in missing(ds)]
        return ds,k,torch.stack(views)

def work(d,gpu):
    configure_torch()
    torch.set_num_threads(1)
    plan=metadata(OUT/'ready.json')
    rows=metadata(verified(OUT/'samples.json',plan['manifest_sha256']))
    cache=np.load(verified(OUT/'cached.npz',plan['cache_sha256']))
    ref={ds:cache[ds+'_'+d] for ds in DS}
    model=frozen_adapter(d,paths(d,'a01')[2])
    batch=32 if d=='fatformer' else 64
    tf=model.tf
    print('loaded',gpu,d,utc(),flush=True)
    with torch.inference_mode():
        replay={}
        for ds in DS:
            ims=[image(ds,rows[ds][i]) for i in (0,len(rows[ds])//2,len(rows[ds])-1)]
            data=torch.stack([tf(im if q==0 else compress(im,q)[0]) for im in ims for q in [0]+Q5])
            scores=model.forward(data.cuda())[0].cpu().numpy().reshape(3,-1)
            match=ref[ds][[0,len(rows[ds])//2,-1]][:,[0]+[(Q12 if ds=='a01' else Q5).index(q)+1 for q in Q5]]
            np.testing.assert_allclose(scores,match,atol=.002,rtol=.0002)
            replay[ds]=float(np.max(np.abs(scores-match)))
        print('replay',replay,flush=True)
        feed=DataLoader(Views(rows,tf),batch_size=None,sampler=stream(d),num_workers=6,
                        pin_memory=True,prefetch_factor=2,multiprocessing_context='fork')
        begun=time.monotonic()
        total=0
        for ds,k,inputs in feed:
            if k%STRIDE==0:
                start=k
                begin=time.monotonic()
                stop=min(k+STRIDE,DS[ds])
                z=np.empty((stop-start,100),np.float32)
                cols=[0]+(Q12 if ds=='a01' else Q5)
                z[:,cols]=ref[ds][start:stop]
                gaps=missing(ds)
            v=inputs.to('cuda:0',non_blocking=True)
            output=torch.cat([model.forward(t)[0] for t in v.split(batch)]).cpu().numpy()
            z[k-start,gaps]=output
            total+=len(gaps)
            if k+1==stop:
                assert np.isfinite(z).all()
                f=OUT/'parts'/d/f'{ds}_{start:05d}'
                np.save(f.with_suffix('.npy'),z)
                stats=dict(ds=ds,d=d,gpu=gpu,start=start,stop=stop,sha256=sha(f.with_suffix('.npy')),utc=utc(),
                    seconds=time.monotonic()-begin,new_forwards=len(gaps)*(stop-start),replay_max=replay)
                dump(f.with_suffix('.json'),stats)
                print(utc(),ds,start,stop,round(stats['seconds'],1),'sec',round(total/(time.monotonic()-begun),2),'views/s',flush=True)
    model.assert_unchanged()
    dump(OUT/'workers'/f'{os.getpid()}.json',dict(d=d,gpu=gpu,forwards=total,unchanged=True,replay=replay,utc=utc()))
if __name__=='__main__':work(sys.argv[1],int(sys.argv[2]))
