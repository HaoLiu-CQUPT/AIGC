from r07_common import *
import subprocess,fcntl,traceback
import numpy as np

def idle(gpu):
    s=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(s[0])<300 and int(s[1])<10
def execute(script,args,key,gpu=None):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);log.close()
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=p.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    return p
def group(stage, script, tasks):
    pending = [(key, args, marker) for key, args, marker in tasks if not (ROOT/marker).exists()]
    jobs = {}
    try:
        while pending or jobs:
            for det,(p,gpu) in list(jobs.items()):
                code=p.poll()
                if code is not None:
                    assert code==0,f'{stage} {det} exited {code}';del jobs[det]
            for gpu in CFG['gpu_pool']:
                if pending and gpu not in [g for _,g in jobs.values()] and idle(gpu):
                    key,args,_=pending.pop(0);jobs[key]=(execute(script,args,stage+'_'+key,gpu),gpu)
            state(stage,active={d:dict(pid=p.pid,gpu=g) for d,(p,g) in jobs.items()},pending=[key for key, _, _ in pending])
            if pending or jobs:time.sleep(10)
    except Exception:
        for p,_ in jobs.values():p.wait()
        raise

def main():
    (ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock()
    dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json'),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        state('PREFLIGHT')
        assert execute('preflight.py', [], 'preflight').wait() == 0, 'preflight failed'
        training = [
            (f'{det}_{variant}', [det, variant], f'training_summary_{det}_{variant}.json')
            for variant in CFG['variants'] for det in CFG['detectors']
        ]
        group('TRAINING', 'r07_train.py', training)
        state('FREEZE')
        assert execute('freeze.py', [], 'freeze').wait() == 0, 'freeze failed'
        evaluation = [
            (f'{scope}_{det}', [scope, det], f'evaluation/{scope}/{det}/summary.json')
            for scope in ['dda_validation', 'a01', 'genimage'] for det in CFG['detectors']
        ]
        group('EVALUATING', 'evaluate.py', evaluation)
        state('REPORT')
        assert execute('report.py', [], 'report').wait() == 0, 'report failed'
        state('COMPLETE')
    except Exception as error:
        dump(ROOT/'failure.json', dict(error=str(error), traceback=traceback.format_exc()))
        state('FAILED', error=str(error))
        raise

if __name__ == '__main__':
    main()
