from r06_common import *
import subprocess,fcntl,traceback

def idle(gpu):
    text=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(text[0])<300 and int(text[1])<10
def main():
    (ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock()
    pending=[d for d in CFG['detectors'] if not (ROOT/f'training_summary_{d}.json').exists()];running={};loghandles=[]
    dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json'),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        state('PREFLIGHT')
        with (ROOT/'logs/preflight.log').open('ab') as prelog:
            assert subprocess.call([sys.executable,'-u',str(ROOT/'scripts/r06_preflight.py')],stdout=prelog,stderr=subprocess.STDOUT)==0,'preflight failed'
        while pending or running:
            for det,(p,gpu) in list(running.items()):
                code=p.poll()
                if code is not None:
                    assert code==0,f'training {det} failed: {code}';del running[det]
            for gpu in CFG['gpu_pool']:
                if pending and gpu not in [g for _,g in running.values()] and idle(gpu):
                    det=pending.pop(0);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PYTHONUNBUFFERED']='1';log=(ROOT/'logs'/f'train_{det}.log').open('ab');loghandles.append(log)
                    p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/r06_train.py'),det],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    running[det]=(p,gpu)
                    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=det,pid=p.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
            state('TRAINING' if running else 'WAITING_RESOURCE',active={k:dict(pid=p.pid,gpu=g) for k,(p,g) in running.items()},pending=pending)
            if pending or running:time.sleep(10)
        files={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'tasks').glob('*/*/*') if p.name in ['result.json','best_bacc.pt','best_bce.pt','scaler.joblib']}
        dump(ROOT/'selection_freeze.json',dict(files=files,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),external_used=False))
        while True:
            free=[g for g in CFG['gpu_pool'] if idle(g)]
            if free:break
            state('WAITING_EXTERNAL_RESOURCE');time.sleep(10)
        state('EVALUATING',gpu=free[0]);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(free[0]);env['PYTHONUNBUFFERED']='1'
        with (ROOT/'logs/evaluate.log').open('ab') as f:
            code=subprocess.call([sys.executable,'-u',str(ROOT/'scripts/r06_evaluate.py')],env=env,stdout=f,stderr=subprocess.STDOUT)
        assert code==0,'evaluation failed'
    except Exception as error:
        # Let already-running sibling training finish; never kill unrelated processes.
        for p,_ in running.values():p.wait()
        dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc()));state('FAILED',error=str(error));raise
    finally:
        for f in loghandles:f.close()
if __name__=='__main__':main()
