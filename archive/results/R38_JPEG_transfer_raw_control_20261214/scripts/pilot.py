from base38 import *
from collections import defaultdict,Counter
import subprocess
def choose():
    chosen={}
    for ds in DS:
        r,ids,_,receipt,_,_=comparison_inputs(ds,'univfd')
        selected=[]
        if ds=='aiginow':
            groups=defaultdict(lambda:defaultdict(dict))
            for k in ids:
                a=r[k]
                groups[a['generator'],a['subset']][Path(a['member']).stem][a['label']]=int(k)
            used=set()
            for g in sorted(groups,key=digest):
                pairs=groups[g]
                candidates=sorted([name for name in pairs if len(pairs[name])==2],key=lambda n:(n in used,digest((g,n))))
                print(g,len(candidates),flush=True)
                assert len(candidates)>=50
                for name in candidates[:50]:
                    used.add(name)
                    selected.extend([pairs[name][0],pairs[name][1]])
        else:
            used=set()
            for y in (0,1):
                count=0
                for k in sorted((i for i in ids if r[i]['label']==y),key=lambda i:digest(r[i]['id'])):
                    key=r[k]['aligned_pixel_sha256']
                    if key in used:continue
                    used.add(key)
                    selected.append(int(k))
                    count+=1
                    if count==500:break
        assert len(set(selected))==len(selected)==(1800 if ds=='aiginow' else 1000)
        chosen[ds]=dict(source=len(ids),sha256=receipt['manifest_sha256'],rows=[r[k] for k in sorted(selected)])
    dump(OUT/'samples.json',chosen)
    dump(OUT/'sample_lock.json',dict(sha256=sha(OUT/'samples.json')))
def worker(d):
    configure_torch()
    chosen=metadata(verified(OUT/'samples.json',metadata(OUT/'sample_lock.json')['sha256']))
    engine=None
    for ds in DS:
        start=time.monotonic()
        target=OUT/f'{ds}_{d}.npz'
        if target.exists(): continue
        entries=chosen[ds]['rows']
        ids=np.array([row['index'] for row in entries])
        r,folder,_,values=ref(ds,d,ids)
        assert all(r[i]['id']==row['id'] for i,row in zip(ids,entries))
        if engine is None:engine=Forwarder(d,folder)
        def load(k):
            try:
                return (r31_inputs.r26.images(r[k]) if ds=='chameleon' else frozen.load_verified(r[k],None))[2]
            except (OSError,ValueError) as e:return repr(e)
        valid,z,h,bad=[],[],[],[]
        for a in range(0,len(ids),48):
            block=ids[a:a+48]
            images=[]
            for j,image in enumerate(engine.workers.map(load,block)):
                if isinstance(image,str):bad.append([int(block[j]),image])
                else:
                    images.append(image)
                    valid.append(a+j)
            if images:
                raw,features=engine.forward((im,0) for im in images)
                jpg,_=engine.forward(((im,q) for im in images for q in Q[1:]),False)
                z.append(np.column_stack([raw,jpg.reshape(-1,5)]))
                h.append(features)
            print(ds,a+len(block),round(time.monotonic()-start,1),flush=True)
        z=np.concatenate(z)
        values={k:v[valid] for k,v in values.items()}
        diff=np.abs(z[:,0]-values[ALIGNED+'_0'])
        print('max logit deviation',diff.max(),flush=True)
        np.testing.assert_allclose(z[:,0],values[ALIGNED+'_0'],atol=.002,rtol=.0002)
        tmp=target.with_suffix('.tmp.npz')
        np.savez(tmp,index=ids[valid],z=z,h=np.concatenate(h),**values)
        tmp.replace(target)
        dump(OUT/f'{ds}_{d}.json',dict(n=len(valid),failures=bad,sha256=sha(target),seconds=time.monotonic()-start,max_error=float(diff.max())))
    if engine:engine.close()
def launch():
    if not (OUT/'sample_lock.json').exists():choose()
    todo=[d for d in DISPLAY if not all((OUT/f'{ds}_{d}.json').exists() for ds in DS)]
    active={}; failures=[]
    while active or todo:
        for gpu,(d,proc) in list(active.items()):
            if proc.poll() is not None:
                if proc.returncode:failures.append(d)
                del active[gpu]
        run=metadata(UP/'external_status.json')
        own={int(row['gpu']):str(row['pid']) for row in run.get('active',{}).values()}
        for gpu in (4,6,3,7,5):
            if gpu in active or not todo:continue
            args=['nvidia-smi','-i',str(gpu),'--format=csv,noheader,nounits']
            pids=subprocess.check_output(args+['--query-compute-apps=pid'],text=True).split()
            if pids and pids!=[own.get(gpu)]:continue
            if int(subprocess.check_output(args+['--query-gpu=memory.free']))<36000:continue
            d=todo.pop(0)
            with (OUT/f'logs/{d}.log').open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__,d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
            active[gpu]=(d,proc)
        dump(OUT/'pilot_status.json',dict(utc=utc(),active={g:d for g,(d,_) in active.items()},todo=todo,failed=failures))
        if active or todo:time.sleep(8)
    assert not failures,failures
if __name__=='__main__':
    check('pilot')
    if len(sys.argv)>1:worker(sys.argv[1])
    else:launch()
