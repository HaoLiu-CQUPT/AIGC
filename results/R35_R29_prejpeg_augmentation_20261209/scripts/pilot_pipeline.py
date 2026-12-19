import fcntl
import json
import os
import subprocess
import sys
import time

from r07_common import CFG, ROOT, dump, metadata, utc, verified


def main():
    for name, digest in metadata(ROOT/'pilot_code_lock.json')['files'].items():
        verified(ROOT/name, digest)
    with (ROOT/'pilot_pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        pending = [det for det in CFG['detectors'] if not (ROOT/'pilot'/det/'result.json').exists()]
        active, failures = {}, {}
        while pending or active:
            for gpu, (detector, process) in list(active.items()):
                code = process.poll()
                if code is not None:
                    del active[gpu]
                    if code or not (ROOT/'pilot'/detector/'result.json').exists():
                        failures[detector] = code or -1
            available = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                                  '--format=csv,noheader,nounits'], text=True)
            idle = {index for index, mem, util in (map(int, row.split(',')) for row in available.splitlines())
                    if mem < 300 and util < 10}
            for gpu in CFG['gpu_pool']:
                if pending and gpu in idle and gpu not in active:
                    detector = pending.pop(0)
                    with (ROOT/'logs'/f'pilot_{detector}.log').open('ab') as log:
                        process = subprocess.Popen([sys.executable, '-u', str(ROOT/'scripts/pilot.py'), detector],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=subprocess.STDOUT)
                    active[gpu] = detector, process
            running = bool(pending or active)
            status = 'CROSSING_PILOT' if running else 'FAILED' if failures else 'PILOT_COMPLETE'
            dump(ROOT/'pilot_status.json', dict(stage=status, UTC=utc(), pending=pending, failures=failures,
                 active={det:dict(pid=proc.pid, gpu=gpu) for gpu, (det, proc) in active.items()}))
            if running:
                time.sleep(8)
        if failures:
            raise RuntimeError(json.dumps(failures))


if __name__ == '__main__':
    main()
