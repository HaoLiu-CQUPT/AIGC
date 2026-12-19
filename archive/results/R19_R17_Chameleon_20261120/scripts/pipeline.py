import fcntl
import os
import subprocess
import sys
import time
import traceback

from r07_common import CFG, ROOT, dump, lock, sha, state
from inputs import ARCHIVE, part_dir, read, shard_ranges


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


def run_group(stage, script, tasks):
    pending = [(args,path) for args,path in tasks if not path.is_file()]
    active, failed = {}, {}
    while pending or active:
        for key,(proc,gpu,receipt) in list(active.items()):
            code = proc.poll()
            if code is not None:
                del active[key]
                if code or not receipt.is_file():
                    failed[key] = dict(exit_code=code,receipt=receipt.is_file())
        free = free_cards() - {gpu for _,gpu,_ in active.values()} if pending else set()
        for gpu in CFG['gpu_pool']:
            if not pending:
                break
            if gpu in free:
                args,receipt = pending.pop(0)
                active['_'.join(args)] = worker(stage,script,args,gpu),gpu,receipt
        state(stage,pending=['_'.join(args) for args,_ in pending],
              active={key:dict(pid=proc.pid,gpu=gpu) for key,(proc,gpu,_) in active.items()},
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
            state('WAIT_UPLOAD')
            while not (ARCHIVE.is_file() and ARCHIVE.with_suffix('.zip.sha256').is_file()):
                time.sleep(10)
            if not (ROOT/'audit_lock.json').is_file():
                run_step('AUDIT','audit.py','audit_lock.json')
            run_step('PREFLIGHT','preflight.py','preflight.json')
            shards = list(enumerate(shard_ranges(read(ROOT/'audit_lock.json')['rows'])))
            extraction = [(detector,index,CFG['detector_cost'][detector]*(end-start))
                          for detector in CFG['detectors'] for index,(start,end) in shards]
            extraction.sort(key=lambda job:-job[2])
            run_group('FEATURES','extract.py',[((det,str(shard)),part_dir(det,shard)/'completion.json')
                                             for det,shard,_ in extraction])
            run_step('LOCK_SAMPLES','lock_samples.py','sample_lock.json')
            run_group('EVALUATION','evaluate.py',[((det,),ROOT/'evaluation'/det/'summary.json')
                                                  for det in CFG['detectors']])
            run_step('REPORT','report.py','completion.json')
            state('COMPLETE')
        except Exception as error:
            dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc()))
            state('FAILED',error=str(error))
            raise


if __name__=='__main__':
    main()
