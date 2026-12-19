"""Coordinate audit, reference replay, smoke inference and full frozen evaluation."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import os
import subprocess
import sys
import time
import traceback

from audit import ROOT, dump, metadata, sha

RUN = metadata(ROOT/'config.json')
JOBS = [(detector, ['new', detector], gpu) for detector, gpu in RUN['detector_gpus'].items()]
JOBS.extend((f'R05_{i}', ['old', str(i), '--workers', str(len(RUN['old_gpus']))], gpu)
            for i,gpu in enumerate(RUN['old_gpus']))


def status(stage, **extra):
    data = dict(status=stage, UTC=datetime.now(timezone.utc).isoformat(), **extra)
    dump(ROOT/'status.json', data)
    print(data, flush=True)


def launch(name, script, args=(), gpu=None):
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with (ROOT/'logs'/f'{name}.log').open('ab') as log:
        return subprocess.Popen([sys.executable, '-u', str(ROOT/'scripts'/script), *args], env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def single(name, script, args=()):
    child = launch(name, script, args)
    if child.wait():
        raise RuntimeError(f'{name} failed. See {ROOT}/logs/{name}.log')


def jobs(stage, flags=()):
    workers = {name:launch(f'{stage}_{name}', 'score.py', [*argv,*flags], gpu)
               for name, argv, gpu in JOBS}
    states = None
    while True:
        current = {name:child.poll() for name, child in workers.items()}
        if current != states:
            status(stage, workers={name:dict(pid=child.pid, exit_code=current[name]) for name,child in workers.items()})
            states = current
        if all(value is not None for value in current.values()):
            break
        time.sleep(4)
    failed = [name for name,value in current.items() if value]
    if failed:
        raise RuntimeError(f'{stage} failed for {failed}')


def await_audit():
    status('AUDITING')
    pid = (ROOT/'audit.pid').read_text().strip()
    while True:
        if (ROOT/'sample_lock.json').is_file():
            return
        path = Path('/proc')/pid/'cmdline'
        try:
            active = str(ROOT/'scripts/audit.py').encode() in path.read_bytes()
        except FileNotFoundError:
            active = False
        if not active:
            if (ROOT/'sample_lock.json').is_file():
                return
            raise RuntimeError('Archive audit exited before locking the sample manifest')
        time.sleep(5)


def recover_r05():
    assert len(RUN['old_gpus']) == 1
    with (ROOT/'r05_recovery.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recovery = ROOT/'r05_recovery.json'

        def record(stage, **extra):
            dump(recovery, dict(status=stage, UTC=datetime.now(timezone.utc).isoformat(), **extra))

        try:
            primary = (ROOT/'pipeline.pid').read_text().strip()
            out = ROOT/'evaluation'/'R05'
            if not (out/'summary_0.json').exists():
                child = launch('FROZEN_EVALUATION_R05_recovery', 'score.py', ['old', '0'], RUN['old_gpus'][0])
                record('R05_RUNNING', pid=child.pid, primary_pid=int(primary),
                       code_lock_sha256=sha(ROOT/'code_lock.json'))
                if child.wait():
                    raise RuntimeError('Recovered R05 worker failed')
            record('R05_COMPLETE_AWAITING_PRIMARY', primary_pid=int(primary))
            command_line = Path('/proc')/primary/'cmdline'
            while True:
                try:
                    if str(ROOT/'scripts/pipeline.py').encode() not in command_line.read_bytes():
                        break
                except FileNotFoundError:
                    break
                time.sleep(15)
            if not (ROOT/'completion.json').exists():
                for detector in RUN['detector_gpus']:
                    assert metadata(ROOT/'evaluation'/detector/'summary.json')['status'] == 'COMPLETE'
                assert metadata(out/'summary_0.json')['status'] == 'COMPLETE'
                status('REPORT')
                single('report','report.py')
                status('COMPLETE', paired_rows=metadata(ROOT/'completion.json')['paired_rows'])
            record('COMPLETE', paired_rows=metadata(ROOT/'completion.json')['paired_rows'])
        except Exception:
            record('FAILED', traceback=traceback.format_exc())
            raise


def main():
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            dump(ROOT/'launch.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
                 code_lock_sha256=sha(ROOT/'code_lock.json'), process=os.getpid(),
                 detector_gpus=RUN['detector_gpus'], old_gpus=RUN['old_gpus']))
            status('MODEL_FREEZE')
            single('model_freeze','score.py',['freeze'])
            jobs('HISTORICAL_REPLAY', ['--historical-only'])
            await_audit()
            (ROOT/'smoke').mkdir(exist_ok=True)
            jobs('SMOKE', ['--smoke'])
            jobs('FROZEN_EVALUATION')
            status('REPORT')
            single('report','report.py')
            status('COMPLETE', paired_rows=metadata(ROOT/'completion.json')['paired_rows'])
        except Exception:
            details = traceback.format_exc()
            dump(ROOT/'failure.json', dict(traceback=details))
            status('FAILED', traceback=details)
            raise


if __name__=='__main__':
    if sys.argv[1:] == ['recover-r05']:
        recover_r05()
    else:
        main()
