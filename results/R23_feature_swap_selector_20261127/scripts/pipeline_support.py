import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config.json').read_text())


def status(stage, **fields):
    from r07_common import dump, utc
    dump(ROOT/'status.json', dict(stage=stage, UTC=utc(), **fields))


def fits():
    pending = [detector for detector in CFG['detectors'] if not (ROOT/'evaluation'/detector/'result.json').is_file()]
    active = {}
    try:
        while pending or active:
            for gpu, (detector, process) in list(active.items()):
                code = process.poll()
                if code is not None:
                    if code or not (ROOT/'evaluation'/detector/'result.json').is_file():
                        raise RuntimeError(f'{detector} exit {code}; see logs/{detector}.log')
                    del active[gpu]
            if pending:
                output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                                  '--format=csv,noheader,nounits'], text=True)
                idle = {idx for idx, memory, usage in (map(int, line.split(',')) for line in output.splitlines())
                        if memory < 300 and usage < 10}
                for gpu in CFG['gpu_pool']:
                    if gpu not in idle or gpu in active or not pending:
                        continue
                    detector = pending.pop(0)
                    with (ROOT/'logs'/f'{detector}.log').open('ab') as log:
                        process = subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/selector_study.py'),detector],
                                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                    active[gpu] = detector, process
            status('DEVELOPMENT', active={det:dict(gpu=gpu, pid=proc.pid) for gpu,(det,proc) in active.items()},
                   pending=pending)
            if pending or active:
                time.sleep(8)
    finally:
        for _, process in active.values():
            if process.poll() is None:
                process.terminate()
            process.wait()
