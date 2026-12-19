import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config.json').read_text())
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    from study import lock, state, summarize
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock()
        from r07_common import dump, sha, utc
        dump(ROOT/'launch.json', dict(pid=os.getpid(), UTC=utc(), code_lock=sha(ROOT/'code_lock.json')))
        active = {}
        pending = [detector for detector in CFG['detectors'] if not (ROOT/'diagnosis'/detector/'result.json').is_file()]
        try:
            while pending or active:
                for gpu, (detector, process) in list(active.items()):
                    result = process.poll()
                    if result is not None:
                        if result or not (ROOT/'diagnosis'/detector/'result.json').is_file():
                            raise RuntimeError(f'{detector} exited with {result}; see logs/{detector}.log')
                        del active[gpu]
                if pending:
                    response = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                                        '--format=csv,noheader,nounits'], text=True)
                    idle = {index for index, used, load in (map(int, row.split(',')) for row in response.splitlines())
                            if used < 300 and load < 10}
                    for gpu in CFG['gpu_pool']:
                        if gpu not in idle or gpu in active or not pending:
                            continue
                        detector = pending.pop(0)
                        with (ROOT/'logs'/f'{detector}.log').open('ab') as log:
                            process = subprocess.Popen([sys.executable, '-u', str(ROOT/'scripts/study.py'), detector],
                                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                                       stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                        active[gpu] = detector, process
                state('DEVELOPMENT', active={det:dict(gpu=gpu, pid=proc.pid)
                      for gpu,(det,proc) in active.items()}, pending=pending)
                if active or pending:
                    time.sleep(8)
            state('REPORT')
            summarize()
            state('DIAGNOSTIC_COMPLETE')
        except Exception:
            dump(ROOT/'failure.json', dict(traceback=traceback.format_exc(), UTC=utc()))
            state('FAILED', trace=traceback.format_exc())
            for _, process in active.values():
                if process.poll() is None:
                    process.terminate()
                process.wait()
            raise


if __name__ == '__main__':
    main()
