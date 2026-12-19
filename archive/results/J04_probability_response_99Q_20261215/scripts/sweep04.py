from worker04 import *
import subprocess
def capacity(gpu):
    args=['nvidia-smi','-i',str(gpu),'--format=csv,noheader,nounits']
    pids=set(subprocess.check_output(args+['--query-compute-apps=pid'],text=True).split())
    own={str(row['pid']) for row in metadata(UP/'external_status.json').get('active',{}).values()}
    return not pids-own and int(subprocess.check_output(args+['--query-gpu=memory.free']))>=35000
def main():
    if not (OUT/'ready.json').exists():prepare()
    for d in DETS:(OUT/'parts'/d).mkdir(parents=True,exist_ok=True)
    (OUT/'workers').mkdir(exist_ok=True)
    weight=dict(dda=2.1,fatformer=2.35,univfd=1,rine4=1.05,c2pclip=1.)
    gpuorder=[4,3,6,5,7,1]
    active={};failed={};start=utc()
    while True:
        for g,(d,proc) in list(active.items()):
            if proc.poll() is not None:
                del active[g]
                if proc.returncode or not (OUT/f'workers/{proc.pid}.json').exists():
                    failed[d]=dict(gpu=g,pid=proc.pid,returncode=proc.returncode)
        left={d:sum((end-i)*len(missing(ds)) for ds,i,end,f in pending(d)) for d in DETS}
        for gpu in gpuorder:
            if gpu in active:continue
            count={d:sum(t==d for t,proc in active.values()) for d in DETS}
            options=[d for d in DETS if d not in failed and left[d] and (not count[d] or left[d]>30000*count[d])]
            if not options or not capacity(gpu):continue
            d=max(options,key=lambda d:(not count[d],left[d]*weight[d]/(1+count[d])))
            log=OUT/'logs'/f'{d}_gpu{gpu}.log'
            with log.open('ab') as f:
                cmd=[sys.executable,'-u',str(OUT/'scripts/worker04.py'),d,str(gpu)]
                proc=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=f,stderr=subprocess.STDOUT)
            active[gpu]=(d,proc)
        progress={d:{ds:0 for ds in DS} for d in DETS}
        for d in DETS:
            for ds,i,end,path in parts(d):
                if path.with_suffix('.json').exists():progress[d][ds]+=end-i
        status=dict(start=start,utc=utc(),active={g:[d,proc.pid] for g,(d,proc) in active.items()},failed=failed,done_images=progress)
        dump(OUT/'status.json',status)
        if not active and not any(left[d] for d in DETS if d not in failed):break
        time.sleep(12)
    assert not failed,failed
    assert all(progress[d]==DS for d in DETS),progress
    dump(OUT/'finished.json',status)
if __name__=='__main__':
    try:main()
    except Exception:
        dump(OUT/'failure.json',dict(traceback=traceback.format_exc()))
        raise
