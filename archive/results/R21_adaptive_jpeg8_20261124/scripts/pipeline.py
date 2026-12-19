import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified


def state(stage, **fields):
    dump(ROOT/'status.json', dict(stage=stage, UTC=utc(), **fields))


def task(key, script, arguments, marker, prereq=()):
    return dict(key=key, script=script, arguments=arguments, marker=marker, prereq=prereq)


def launch(job, gpu=None):
    environment = os.environ.copy()
    if gpu is not None:
        environment['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with (ROOT/'logs'/f'{job["key"]}.log').open('ab') as log:
        process = subprocess.Popen([sys.executable, '-u', str(ROOT/'scripts'/job['script']), *job['arguments']],
                                   env=environment, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    return process


def idle():
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    return {index for index, memory, activity in (map(int, line.split(',')) for line in result.splitlines())
            if memory < 300 and activity < 10}


def run_group(stage, jobs):
    pending = [job for job in jobs if not (ROOT/job['marker']).exists()]
    active, failed = {}, {}
    while pending or active:
        for gpu, (job, process) in list(active.items()):
            status = process.poll()
            if status is not None:
                del active[gpu]
                if status or not (ROOT/job['marker']).exists():
                    failed[job['key']] = status or -1
        available = idle() if pending else set()
        for gpu in CFG['gpu_pool']:
            if gpu in active or gpu not in available:
                continue
            ready = next((job for job in pending if all((ROOT/path).exists() for path in job['prereq'])), None)
            if ready is not None:
                pending.remove(ready)
                active[gpu] = ready, launch(ready, gpu)
        current = {job['key']:dict(pid=process.pid, gpu=gpu) for gpu, (job, process) in active.items()}
        state(stage, active=current, pending=[job['key'] for job in pending], failures=failed)
        if pending and not active and not any(all((ROOT/path).exists() for path in job['prereq']) for job in pending):
            raise RuntimeError(f'{stage} prerequisites failed: {failed}')
        if pending or active:
            time.sleep(8)
    if failed:
        raise RuntimeError(f'{stage} failed: {failed}')


def freeze():
    catalog = []
    for detector in CFG['detectors']:
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                folder = Path('tasks')/detector/f'{variant}_seed{seed}'
                path = ROOT/folder/'result.json'
                item = metadata(path)
                assert item['status'] == 'COMPLETE'
                assert item['train_images'] == 50000 and item['val_images'] == 5000
                for name, digest in item['files'].items():
                    verified(ROOT/folder/name, digest)
                catalog.append(dict(item, task=folder.as_posix(), result_sha256=sha(path)))
    dump(ROOT/'model_catalog.json', catalog)
    dump(ROOT/'development_freeze.json', dict(status='FROZEN', trained_tasks=len(catalog), UTC=utc(),
                                              catalog_sha256=sha(ROOT/'model_catalog.json')))


def main():
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock()
        if not (ROOT/'launch.json').exists():
            dump(ROOT/'launch.json', dict(pid=os.getpid(), started_UTC=utc(), code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            if not (ROOT/'preflight.json').exists():
                state('PREFLIGHT')
                assert launch(task('preflight','preflight.py', [], 'preflight.json')).wait() == 0, 'preflight.log'
            jobs = []
            for detector in CFG['detectors']:
                prepared = f'development_cache/{detector}/completion.json'
                jobs.extend([task(f'extract_{detector}', 'development.py', ['extract', detector], prepared),
                             task(f'train_{detector}_fixed','development.py',['train',detector,'fixed'],
                                  f'training_summary_{detector}_fixed.json')])
            for detector in CFG['detectors']:
                for variant in CFG['variants'][1:]:
                    jobs.append(task(f'train_{detector}_{variant}', 'development.py',['train',detector,variant],
                                     f'training_summary_{detector}_{variant}.json',
                                     [f'development_cache/{detector}/completion.json']))
            run_group('DEVELOPMENT', jobs)
            if not (ROOT/'development_freeze.json').exists():
                state('FREEZE')
                freeze()
            jobs = [task(f'external_{detector}_{dataset}', 'external.py', [detector,dataset],
                         f'evaluation/{detector}/{dataset}/summary.json')
                    for dataset in CFG['datasets'] for detector in CFG['detectors']]
            run_group('EXTERNAL', jobs)
            state('REPORT')
            assert launch(task('report', 'report.py', [], 'completion.json')).wait() == 0, 'report.log'
            state('COMPLETE')
        except Exception:
            failure = dict(UTC=utc(), traceback=traceback.format_exc())
            dump(ROOT/'failure.json', failure)
            state('FAILED', **{key:value for key,value in failure.items() if key!='UTC'})
            raise


if __name__ == '__main__':
    main()
