import fcntl
import os
import subprocess
import sys
import time
import traceback

from inputs import PARAMS, ROOT, check_sources, dump, jobs, lock, out_folder, sha
from run_common import utc


def launch(name,script,arguments,gpu=None):
    environment=os.environ.copy()
    if gpu is not None:
        environment['CUDA_VISIBLE_DEVICES']=str(gpu)
    with (ROOT/'logs'/f'{name}.log').open('ab') as log:
        return subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*map(str,arguments)],
                                env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)


def update(stage,**fields):
    dump(ROOT/'status.json',dict(stage=stage,UTC=utc(),**fields))


def available_gpus():
    result=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'],text=True)
    return {index for index,memory,utilization in (map(int,line.split(',')) for line in result.splitlines())
            if memory<300 and utilization<10}


def name(job):
    dataset,detector,part,_=job
    return f'{dataset}_{detector}_part{part}'


def marker(job):
    dataset,detector,part,_=job
    return out_folder(dataset,detector,part)/'summary.json'


def done(dataset):
    return (ROOT/'reports'/dataset/'completion.json').is_file()


def run():
    plan=jobs()
    queued=[job for job in plan if not marker(job).exists()]
    active,reporting,failures={},{},{}
    while True:
        for gpu,(job,worker) in list(active.items()):
            code=worker.poll()
            if code is not None:
                del active[gpu]
                if code or not marker(job).exists():
                    failures[name(job)]=code or -1
        for dataset,worker in list(reporting.items()):
            code=worker.poll()
            if code is not None:
                del reporting[dataset]
                if code or not done(dataset):
                    failures[f'report_{dataset}']=code or -1
        available=available_gpus() if queued else set()
        for gpu in PARAMS['gpu_pool']:
            if queued and gpu in available and gpu not in active:
                job=queued.pop(0)
                active[gpu]=job,launch(name(job),'worker.py',job,gpu)
        for dataset in PARAMS['datasets']:
            if not done(dataset) and dataset not in reporting and f'report_{dataset}' not in failures:
                if all(marker(job).is_file() for job in plan if job[0]==dataset):
                    reporting[dataset]=launch(f'report_{dataset}','report_run.py',(dataset,))
        update('EXTERNAL',active={name(job):dict(gpu=gpu,pid=worker.pid) for gpu,(job,worker) in active.items()},
               queued=[name(job) for job in queued],reporting=list(reporting),failures=failures,
               completed=[dataset for dataset in PARAMS['datasets'] if done(dataset)])
        if not (active or queued or reporting):
            break
        time.sleep(8)
    if failures:
        raise RuntimeError(failures)
    assert launch('report_all','report_run.py',('all',)).wait()==0
    assert (ROOT/'completion.json').exists()
    update('COMPLETE')


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (ROOT/'launch.json').exists():
            dump(ROOT/'launch.json',dict(UTC=utc(),pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json')))
        update('PREFLIGHT')
        try:
            dump(ROOT/'scope_lock.json',check_sources())
            run()
        except Exception:
            traceback.print_exc()
            error=traceback.format_exc()
            dump(ROOT/'failure.json',dict(UTC=utc(),traceback=error))
            update('FAILED',traceback=error)
            raise


if __name__=='__main__':
    main()
