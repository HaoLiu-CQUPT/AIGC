from vae06 import *
from data import compress,frozen_adapter
from run05 import QS as Q12
Q=[0,95,90,80,60,40]
slots=[Q12.index(q) for q in Q]
def fold(d):return P/'parts'/d
def needed(d,k):
    f=fold(d)
    pid=f/f'{k}.pid'
    return not (f/f'{k}.json').exists() and not (pid.exists() and Path('/proc',pid.read_text()).exists())
def stream(d):
    while True:
        k=claim(fold(d),range(N//B))
        if k is None:return
        yield from range(k*B,(k+1)*B)
def images(i):
    rec=metadata(P/'vae'/f'{i//B}.json')
    return [Image.fromarray(arr) for arr in np.load(verified(cache(i),rec['files'][str(i)]))]
def transformed(im,tf):
    return [tf(compress(im,q)[0] if q else im) for q in Q]
class Views:
    def __init__(self,tf):self.tf=tf
    def __getitem__(self,i):
        g,v=images(i)
        jobs=([g,v] if i<6800 else [v])
        return i,torch.stack([a for im in jobs for a in transformed(im,self.tf)])
def work(d):
    configure_torch()
    torch.set_num_threads(1)
    model=frozen_adapter(d,paths(d,'a01')[2])
    records=getrows()
    z4=np.load(verified(J4/'cached.npz',metadata(J4/'ready.json')['cache_sha256']))['a01_'+d][:,slots]
    z5=np.load(verified(J5/(d+'.npz'),metadata(J5/(d+'.json'))['sha256']))['blur'][:,slots]
    batch=32 if d=='fatformer' else 64
    with torch.inference_mode():
        checks=[0,3300,6799,6800,9100,11799]
        test=[];ref=[]
        for i in checks:
            x=aligned(records[i])
            g=images(i)[0]
            assert g.tobytes()==filtered(x).tobytes()
            test.extend(transformed(x if i<6800 else g,model.tf))
            ref.append(z4[i] if i<6800 else z5[i-6800])
        def predict(t):
            return torch.cat([model.forward(b)[0] for b in t.cuda(non_blocking=True).split(batch)]).cpu().numpy()
        replay=predict(torch.stack(test)).reshape(len(checks),6)
        np.testing.assert_allclose(replay,ref,atol=.002,rtol=.0002)
        err=float(np.max(np.abs(replay-np.array(ref))))
        print(utc(),d,'replay',err,flush=True)
        loader=torch.utils.data.DataLoader(Views(model.tf),batch_size=10,sampler=stream(d),num_workers=4,
                     pin_memory=True,prefetch_factor=2,multiprocessing_context='fork')
        for ix,views in loader:
            i=int(ix[0]);k=i//B
            assert ix.tolist()==list(range(i,i+10))
            if i%B==0:
                t=time.monotonic();z=np.empty((B,2,6),dtype='float32')
                if i>=6800:z[:,0]=z5[i-6800:i-6800+B]
            start=i%B
            z[start:start+10,int(i>=6800):]=predict(views.flatten(0,1)).reshape(10,-1,6)
            if start+10==B:
                assert np.isfinite(z).all()
                path=fold(d)/f'{k}.npy'
                np.save(path,z)
                dump(fold(d)/f'{k}.json',dict(k=k,sha256=sha(path),detector=d,utc=utc(),replay=err))
                print(utc(),d,k,round(time.monotonic()-t,1),flush=True)
    model.assert_unchanged()
    dump(P/'workers'/f'{os.getpid()}.json',dict(detector=d,unchanged=True,utc=utc(),replay=err))
def main():
    while not (P/'vae_done.json').exists():
        assert not metadata(P/'vae_status.json')['failed']
        time.sleep(5)
    (P/'workers').mkdir(exist_ok=True)
    for d in DETS:fold(d).mkdir(exist_ok=True,parents=True)
    active={};failed={};start=utc()
    while True:
        for g,(d,proc) in list(active.items()):
            if proc.poll() is not None:
                del active[g]
                if proc.returncode or not (P/'workers'/f'{proc.pid}.json').exists():failed[d]=proc.returncode
        remain={d:sum(2 if i<68 else 1 for i in range(N//B) if needed(d,i)) for d in DETS}
        completed={d:len(list(fold(d).glob('*.json')))*B for d in DETS}
        weights=dict(dda=3.1,fatformer=3.,univfd=1.,rine4=1.,c2pclip=1.)
        for g in CFG['gpu_pool']:
            if g in active:continue
            cnt={d:sum(d==v[0] for v in active.values()) for d in DETS}
            opts=[d for d in DETS if d not in failed and remain[d]>cnt[d]*7]
            if not opts or not idle(g):continue
            d=max(opts,key=lambda d:(not cnt[d],remain[d]*weights[d]/(1+cnt[d])))
            with (P/'logs'/f'{d}_{g}.log').open('ab') as f:
                proc=subprocess.Popen([sys.executable,'-u',__file__,d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=f,stderr=subprocess.STDOUT)
            active[g]=(d,proc)
        dump(P/'score_status.json',dict(active={g:[d,s.pid] for g,(d,s) in active.items()},start=start,utc=utc(),failed=failed,done=completed))
        if not active and all(not remain[d] or d in failed for d in DETS):break
        time.sleep(6)
    assert not failed and all(v==N for v in completed.values())
    dump(P/'score_done.json',dict(start=start,utc=utc(),done=completed))
if __name__=='__main__':
    if len(sys.argv)>1:work(sys.argv[1])
    else:main()
