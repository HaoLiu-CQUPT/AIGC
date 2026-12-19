import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JOBS = [('chameleon', d) for d in ('dda','rine4','univfd','c2pclip','fatformer')]
JOBS += [('synthbuster', d) for d in ('dda','c2pclip','rine4','univfd','fatformer')]


def run():
    pending=[j for j in JOBS if not (ROOT/'evaluation'/j[0]/j[1]/'completion.json').exists()]
    active, failures = {}, []
    while pending or active:
        for gpu,(job,worker) in list(active.items()):
            code = worker.poll()
            if code is not None:
                if code:
                    failures.append(job)
                del active[gpu]
        stats = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                        '--format=csv,noheader,nounits'],text=True)
        for line in stats.splitlines():
            gpu,memory,util = map(int,line.split(','))
            if not pending or gpu in active or memory>=300 or util>=10:
                continue
            job=pending.pop(0)
            with (ROOT/'logs'/('_'.join(job)+'.log')).open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/worker.py'),*job],
                                      env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=log)
            active[gpu]=job,proc
        temp=ROOT/'status.tmp'
        temp.write_text(json.dumps(dict(active=[j for j,_ in active.values()],pending=pending,failures=failures)))
        temp.replace(ROOT/'status.json')
        if active or pending:
            time.sleep(8)
    if failures:
        raise RuntimeError(failures)
    subprocess.run([sys.executable,str(ROOT/'scripts/summary.py')],check=True)


if __name__=='__main__':
    run()
