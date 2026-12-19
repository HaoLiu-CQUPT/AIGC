from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]

from evaluate import RUN, dump, metadata, sha


def status(stage, **fields):
    dump(ROOT/'status.json',dict(stage=stage,UTC=datetime.now(timezone.utc).isoformat(),**fields))


def launch(name, script, arguments, gpu=None):
    environment = dict(os.environ,PYTHONUNBUFFERED='1')
    if gpu is not None:
        environment['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with (ROOT/'logs'/f'{name}.log').open('ab') as log:
        return subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*arguments],
                                env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)


def run():
    with (ROOT/'pipeline.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json')))
        active = {}
        try:
            status('PREFLIGHT')
            assert launch('preflight','evaluate.py',['lock']).wait()==0, 'See preflight.log'
            old_folder = ROOT/'evaluation'/'chameleon'/'R05'
            old_marks = [old_folder/f'summary_{worker}.json' for worker in range(RUN['old_workers'])]
            markers = {f'R05_{worker}':(marker,) for worker,marker in enumerate(old_marks)}
            markers.update({f'{dataset}_{detector}':(ROOT/'evaluation'/dataset/detector/'summary.json',)
                            for dataset in ('synthbuster','chameleon') for detector in RUN['detectors']})
            jobs = {f'R05_{worker}':['old',str(worker)] for worker in range(RUN['old_workers'])}
            jobs.update({f'{dataset}_{detector}':['new',detector,dataset]
                         for dataset in ('synthbuster','chameleon') for detector in RUN['detectors']})
            pending = [name for name in jobs if not all(path.is_file() for path in markers[name])]
            reported = set()
            failures = {}
            while True:
                for name,(process,gpu) in list(active.items()):
                    code = process.poll()
                    if code is not None:
                        if code or not all(path.is_file() for path in markers[name]):
                            failures[name] = dict(exit_code=code,log=f'logs/{name}.log')
                        del active[name]
                for dataset in ('synthbuster','chameleon'):
                    if dataset in reported:
                        continue
                    if any(not (ROOT/'evaluation'/dataset/detector/'summary.json').is_file() for detector in RUN['detectors']):
                        continue
                    if dataset=='chameleon' and not all(path.is_file() for path in old_marks):
                        continue
                    name = f'report_{dataset}'
                    if name in failures:
                        continue
                    code = launch(name,'report.py',[dataset]).wait()
                    if code:
                        failures[name] = dict(exit_code=code,log=f'logs/{name}.log')
                    else:
                        reported.add(dataset)
                if not pending and not active:
                    break
                output = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                                 '--format=csv,noheader,nounits'],text=True)
                idle = {idx for idx,memory,usage in (map(int,line.split(',')) for line in output.splitlines())
                        if memory<300 and usage<10}
                for gpu in RUN['gpu_pool']:
                    if gpu not in idle or any(current==gpu for _,current in active.values()):
                        continue
                    eligible = [name for name in pending if name.startswith('R05_') or
                                sum(not tag.startswith('R05_') for tag in active)<RUN['parallel_new']]
                    if eligible:
                        name = eligible[0]
                        pending.remove(name)
                        active[name] = launch(name,'evaluate.py',jobs[name],gpu),gpu
                status('FROZEN_EVALUATION',active={name:dict(pid=proc.pid,gpu=gpu) for name,(proc,gpu) in active.items()},
                       pending=pending,reported=sorted(reported),failures=failures)
                time.sleep(8)
            dataset_results = {dataset:metadata(ROOT/dataset/'completion.json') for dataset in sorted(reported)}
            if failures:
                raise RuntimeError(f'Failed jobs: {failures}; reported: {sorted(reported)}')
            assert set(dataset_results)=={'synthbuster','chameleon'}
            dump(ROOT/'completion.json',dict(status='COMPLETE',trained=False,datasets=dataset_results))
            status('COMPLETE',reported=sorted(reported))
        except Exception:
            trace = traceback.format_exc()
            dump(ROOT/'failure.json',dict(traceback=trace))
            status('FAILED',traceback=trace)
            for process,_ in active.values():
                if process.poll() is None:
                    process.terminate()
                process.wait()
            raise


if __name__=='__main__':
    run()
