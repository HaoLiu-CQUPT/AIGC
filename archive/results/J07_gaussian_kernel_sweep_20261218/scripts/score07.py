from vae07 import *
from data import compress,frozen_adapter
Q=[0,95,90,80,60,40]
blocks=N//B
for f,h in metadata(OUT/'score_lock.json')['files'].items():verified(OUT/f,h)
def part(d):return OUT/'parts'/d
def key(t):return K[t//blocks],t%blocks
def images(k,i):
    root=folder(k)
    hashes=metadata(root/'vae'/f'{i//B}.json')['files']
    path=verified(root/'cache'/str(i//B)/f'{i}.npy',hashes[str(i)])
    return [Image.fromarray(a) for a in np.load(path)]
def views(im,tf):
    return [tf(im if q==0 else compress(im,q)[0]) for q in Q]
class Dataset:
    def __init__(self,tf):self.tf=tf
    def __getitem__(self,n):
        k=K[n//N];i=n%N
        return n,torch.stack([x for im in images(k,i) for x in views(im,self.tf)])
def stream(d):
    while True:
        t=claim(part(d),range(blocks*len(K)))
        if t is None:return
        yield from range(t*B,(t+1)*B)
def worker(d):
    configure_torch()
    torch.set_num_threads(1)
    model=frozen_adapter(d,paths(d,'a01')[2])
    records=getrows()
    refs=np.load(J/'refs.npz')
    batch=32 if d=='fatformer' else 64
    with torch.inference_mode():
        def predict(t):
            return torch.cat([model.forward(b)[0] for b in t.cuda(non_blocking=True).split(batch)]).cpu().numpy()
        check=[0,3300,6799,6800,9100,11799]
        tensors=[]
        for i in check:
            x=aligned(records[i])
            for k in K:assert images(k,i)[0].tobytes()==kernel(x,k).tobytes()
            tensors.extend(views(x,model.tf))
        a=predict(torch.stack(tensors)).reshape(len(check),6)
        expected=refs[d+'_raw'][check]
        np.testing.assert_allclose(a,expected,atol=.002,rtol=.0002)
        err=float(np.max(np.abs(a-expected)))
        print(utc(),d,'replay',err,flush=True)
        loader=torch.utils.data.DataLoader(Dataset(model.tf),batch_size=10,sampler=stream(d),num_workers=4,pin_memory=True,prefetch_factor=2,multiprocessing_context='fork')
        for ix,inputs in loader:
            n=int(ix[0]);t=n//B;start=n%B
            assert ix.tolist()==list(range(n,n+10))
            if start==0:
                tok=time.monotonic()
                z=np.empty((B,2,6),np.float32)
            z[start:start+10]=predict(inputs.flatten(0,1)).reshape(10,2,6)
            if start==B-10:
                assert np.isfinite(z).all()
                k,b=key(t)
                path=part(d)/f'{t}.npy'
                np.save(path,z)
                dump(part(d)/f'{t}.json',dict(k=k,block=b,detector=d,utc=utc(),sha256=sha(path),replay=err))
                print(utc(),d,k,b,round(time.monotonic()-tok,2),flush=True)
    model.assert_unchanged()
    dump(OUT/'workers'/f'{os.getpid()}.json',dict(d=d,utc=utc(),unchanged=True,replay=err))
def main():
    while not (OUT/'vae_done.json').exists():
        assert not metadata(OUT/'vae_status.json')['failed']
        time.sleep(6)
    (OUT/'workers').mkdir(exist_ok=True)
    for d in DETS:part(d).mkdir(exist_ok=True,parents=True)
    active={};failed={};start=utc()
    while True:
        for gpu,(d,proc) in list(active.items()):
            if proc.poll() is not None:
                del active[gpu]
                if proc.returncode or not (OUT/'workers'/f'{proc.pid}.json').exists():failed[d]=proc.returncode
        done={d:len(list(part(d).glob('*.json')))*B for d in DETS}
        remaining={d:(N*len(K)-done[d])//B for d in DETS}
        weights=dict(dda=3.1,fatformer=3.,rine4=1.,univfd=1.,c2pclip=1.)
        for gpu in CFG['gpu_pool']:
            if gpu in active:continue
            cnt={d:sum(d==v[0] for v in active.values()) for d in DETS}
            opts=[d for d in DETS if d not in failed and remaining[d]>cnt[d]*5]
            if not opts or not idle(gpu):continue
            d=max(opts,key=lambda d:(not cnt[d],remaining[d]*weights[d]/(1+cnt[d])))
            with (OUT/'logs'/f'{d}_{gpu}.log').open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__,d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
            active[gpu]=(d,proc)
        dump(OUT/'score_status.json',dict(start=start,utc=utc(),active={g:(d,proc.pid) for g,(d,proc) in active.items()},failed=failed,done=done))
        if not active and all(d in failed or remaining[d]==0 for d in DETS):break
        time.sleep(6)
    assert not failed and all(n==N*len(K) for n in done.values())
    dump(OUT/'score_done.json',dict(start=start,utc=utc(),done=done))
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:main()
