from r07_common import *
import subprocess,fcntl,traceback

def idle(gpu):
    s=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(s[0])<300 and int(s[1])<10
def execute(script,args,key,gpu=None):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);log.close()
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=p.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    return p
def group(stage, tasks):
    pending = [task for task in tasks if not (ROOT/task['marker']).exists()]
    jobs = {}
    failures = {}
    try:
        while pending or jobs:
            for det,(p,gpu) in list(jobs.items()):
                code=p.poll()
                if code is not None:
                    del jobs[det]
                    if code:
                        failures[det] = code
            for gpu in CFG['gpu_pool']:
                if not pending or gpu in [g for _,g in jobs.values()]:
                    continue
                extractions = sum(key.startswith('residual_') for key in jobs)
                ready = [
                    task for task in pending
                    if all((ROOT/path).exists() for path in task['requires'])
                    and (task['script']!='extract_residual.py' or stage!='DEVELOPMENT' or extractions<2)
                ]
                if ready and idle(gpu):
                    task = ready[0]
                    pending.remove(task)
                    key = task['key']
                    jobs[key] = execute(task['script'],task['args'],stage+'_'+key,gpu),gpu
            state(stage,active={d:dict(pid=p.pid,gpu=g) for d,(p,g) in jobs.items()},
                  pending=[task['key'] for task in pending],failures=failures)
            if pending and not jobs and not any(all((ROOT/path).exists() for path in task['requires']) for task in pending):
                raise RuntimeError(f'{stage} blocked by failed prerequisites: {failures}')
            if pending or jobs:time.sleep(10)
        if failures:
            raise RuntimeError(f'{stage} failed workers: {failures}')
    except Exception:
        for p,_ in jobs.values():p.wait()
        raise


def job(key, script, args, marker, requires=()):
    return dict(key=key,script=script,args=args,marker=marker,requires=requires)


def extraction(detector, dataset):
    return job(f'residual_{detector}_{dataset}', 'extract_residual.py', [detector,dataset],
               f'residual_features/{dataset}/{detector}/completion.json')

def main():
    (ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock()
    dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json'),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        state('PREFLIGHT')
        assert execute('preflight.py', [], 'preflight').wait() == 0, 'preflight failed'
        dev = {det:extraction(det,'dda_validation') for det in CFG['detectors']}
        training = [
            job(f'{det}_{variant}','r07_train.py',[det,variant],f'training_summary_{det}_{variant}.json',
                [dev[det]['marker']] if variant.endswith('_pixel_residual') else [])
            for variant in CFG['variants'] for det in CFG['detectors']
        ]
        group('DEVELOPMENT', [*dev.values(),*training])
        state('FREEZE')
        assert execute('freeze.py', [], 'freeze').wait() == 0, 'freeze failed'
        external = [extraction(det,dataset) for det in CFG['detectors'] for dataset in ('a01','genimage')]
        evaluation = [
            job(f'eval_{det}','evaluate.py',[det],f'evaluation/{det}/summary.json',
                [task['marker'] for task in external if task['args'][0]==det])
            for det in CFG['detectors']
        ]
        group('EXTERNAL', [*external,*evaluation])
        state('REPORT')
        assert execute('report.py', [], 'report').wait() == 0, 'report failed'
        state('COMPLETE')
    except Exception as error:
        dump(ROOT/'failure.json', dict(error=str(error), traceback=traceback.format_exc()))
        state('FAILED', error=str(error))
        raise

if __name__ == '__main__':
    main()
