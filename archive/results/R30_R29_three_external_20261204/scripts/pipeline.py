import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_common import CFG, DETECTORS, ROOT, dump, lock, read, sha, utc


def launch(name,script,args=(),gpu=None):
    env=os.environ.copy()
    for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[variable]='2'
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES']=str(gpu)
    with (ROOT/'logs'/f'{name}.log').open('ab') as log:
        return subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],
                                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)


def idle():
    listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    return {index for index,mem,util in (map(int,row.split(',')) for row in listing.splitlines())
            if mem<300 and util<10}


def state(stage,**fields):
    dump(ROOT/'status.json',dict(stage=stage,UTC=utc(),**fields))


def job_list():
    jobs=[]
    for dataset in CFG['datasets']:
        for detector in DETECTORS:
            parts=2 if dataset=='aigibench' and detector in ('dda','fatformer') else 1
            hours={'genimage':(13,5),'aigibench':(31,12),'aiginow':(11,5)}[dataset]
            priority=hours[0 if detector in ('dda','fatformer') else 1]/parts
            for part in range(parts):
                jobs.append(dict(dataset=dataset,detector=detector,part=part,parts=parts,priority=priority,
                                 script='external_score.py',args=(dataset,detector,str(part),str(parts))))
    jobs.append(dict(dataset='aiginow',detector='R05',part=0,parts=1,priority=8,script='old_score.py',args=('0','1')))
    return sorted(jobs,key=lambda job:(job['dataset']=='genimage',job['priority']),reverse=True)


def identity(job):
    return f"{job['dataset']}_{job['detector']}_part{job['part']}"


def marker(job):
    return ROOT/'evaluation'/job['dataset']/job['detector']/f"part{job['part']}"/'summary.json'


def alive(pid_file,script):
    try:
        pid=pid_file.read_text().strip()
        return script.encode() in (Path('/proc')/pid/'cmdline').read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False


def run():
    jobs=job_list()
    actives,reporting,errors={}, {}, {}
    todo=[job for job in jobs if not marker(job).is_file()]
    delay=0
    while True:
        for gpu,(job,child) in list(actives.items()):
            code=child.poll()
            if code is not None:
                del actives[gpu]
                if code or not marker(job).is_file():
                    errors[identity(job)]=code or -1
        for dataset,child in list(reporting.items()):
            code=child.poll()
            if code is not None:
                del reporting[dataset]
                if code or not (ROOT/'reports'/dataset/'completion.json').exists():
                    errors[f'report_{dataset}']=code or -1
        audit=ROOT/'audit'/'sample_lock.json'
        audit_ready=audit.exists()
        if not audit_ready and not alive(ROOT/'inventory.pid','inventory.py'):
            delay+=1
            if delay>=3 and 'inventory' not in errors:
                errors['inventory']='AIGI-Now inventory exited. See logs/inventory.log.'
        else:
            delay=0
        available=idle() if todo else set()
        for gpu in CFG['gpu_pool']:
            if gpu not in available or gpu in actives:
                continue
            ready=next((job for job in todo if job['dataset']!='aiginow' or audit_ready),None)
            if ready:
                todo.remove(ready)
                actives[gpu]=ready,launch(identity(ready),ready['script'],ready['args'],gpu)
        for ds in CFG['datasets']:
            if ds not in reporting and f'report_{ds}' not in errors and not (ROOT/'reports'/ds/'completion.json').exists():
                if all(marker(job).exists() for job in jobs if job['dataset']==ds):
                    reporting[ds]=launch(f'report_{ds}','summarize_run.py',(ds,))
        state('EXTERNAL',active={identity(job):dict(gpu=gpu,pid=child.pid) for gpu,(job,child) in actives.items()},
              queued=[identity(job) for job in todo],reporting=list(reporting),failures=errors,
              completed=[ds for ds in CFG['datasets'] if (ROOT/'reports'/ds/'completion.json').exists()])
        if not actives and not reporting:
            if not todo:
                break
            if 'inventory' in errors and all(job['dataset']=='aiginow' for job in todo):
                break
        time.sleep(9)
    if errors:
        raise RuntimeError(errors)
    child=launch('report_all','summarize_run.py',('all',))
    assert child.wait()==0 and (ROOT/'completion.json').exists()


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (ROOT/'launch.json').is_file():
            dump(ROOT/'launch.json',dict(UTC=utc(),pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            if not (ROOT/'scope_lock.json').exists():
                state('PREFLIGHT')
                process=launch('preflight','preflight.py')
                assert process.wait()==0 and (ROOT/'scope_lock.json').exists()
            run()
            state('COMPLETE')
        except Exception:
            failure=dict(UTC=utc(),traceback=traceback.format_exc())
            dump(ROOT/'failure.json',failure)
            state('FAILED',**{name:value for name,value in failure.items() if name!='UTC'})
            raise


if __name__=='__main__':
    main()
