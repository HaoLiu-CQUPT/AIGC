import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

from r07_common import CFG, ROOT, dump, lock, sha, state


def worker(stage, script, args=(), gpu=None):
    env = os.environ.copy()
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    key = '_'.join([stage,*args])
    with (ROOT/'logs'/f'{key}.log').open('ab') as log:
        child = subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],
                                 env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    return child


def free_cards():
    command = ['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    rows = [list(map(int,line.split(','))) for line in subprocess.check_output(command,text=True).splitlines()]
    return {i for i,mem,use in rows if mem<300 and use<10}


def run_group(stage, script, marker, extra=()):
    pending = [detector for detector in CFG['detectors'] if not marker(detector).is_file()]
    active, failed = {}, {}
    while pending or active:
        for det,(proc,gpu) in list(active.items()):
            code = proc.poll()
            if code is not None:
                del active[det]
                if code or not marker(det).is_file():
                    failed[det] = dict(exit_code=code,receipt=marker(det).is_file())
        free = free_cards() - {gpu for _,gpu in active.values()} if pending else set()
        for gpu in CFG['gpu_pool']:
            if not pending:
                break
            if gpu in free:
                detector = pending.pop(0)
                active[detector] = (worker(stage,script,(detector,*extra),gpu),gpu)
        state(stage,pending=pending,active={d:dict(pid=proc.pid,gpu=gpu) for d,(proc,gpu) in active.items()},
              failures=failed)
        if pending or active:
            time.sleep(10)
    assert not failed, failed


def run_step(stage, script, receipt):
    state(stage)
    assert worker(stage,script).wait()==0 and (ROOT/receipt).is_file(), stage


def main():
    lock()
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'pipeline.lock').open('a') as lockfile:
        fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dump(ROOT/'launch.json',dict(pid=os.getpid(),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                                     code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            run_step('PREFLIGHT','preflight.py','preflight.json')
            run_group('RESIDUAL','extract_residual.py',
                      lambda det: ROOT/'residual_features/synthbuster'/det/'completion.json',('synthbuster',))
            run_step('LOCK_SAMPLES','lock_samples.py','sample_lock.json')
            run_group('EVALUATION','evaluate.py',lambda det: ROOT/'evaluation'/det/'summary.json')
            run_step('REPORT','report.py','completion.json')
            state('COMPLETE')
        except Exception as error:
            dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc()))
            state('FAILED',error=str(error))
            raise


if __name__=='__main__':
    main()
