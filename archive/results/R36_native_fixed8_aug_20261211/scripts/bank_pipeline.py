from r07_common import CFG, ROOT, dump, metadata, sha, utc, lock
from jobs import runner
import os,traceback,fcntl
with (ROOT/'bank.lock').open('a') as handle:
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock()
    if not (ROOT/'launch.json').exists():
        dump(ROOT/'launch.json',dict(UTC=utc(),pid=os.getpid(),gpu_pool=CFG['gpu_pool'],lock=sha(ROOT/'code_lock.json')))
    jobs=[]
    for d in ['dda','fatformer','univfd','rine4','c2pclip']:
        for split in ('clean','mild','val'):
            n=1 if split=='val' else CFG['lanes'][d]
            for lane in range(n):
                name=f'{split}_{lane}'
                jobs.append(runner.task(f'bank_{d}_{name}','bank.py',[d,split,str(lane)],f'banks/{d}/{name}/completion.json'))
    try:
        # Interleave the slower encoders, then fill gaps with shorter jobs.
        jobs.sort(key=lambda j: (j['arguments'][1]=='val', int(j['arguments'][2]),j['arguments'][0] not in ('dda','fatformer')))
        runner.run_group('EXTRACTING',jobs)
        dump(ROOT/'banks_complete.json',dict(UTC=utc(),files={j['marker']:sha(ROOT/j['marker']) for j in jobs}))
        runner.state('BANKS_COMPLETE')
    except Exception:
        runner.state('BANKS_FAILED',error=traceback.format_exc())
        raise
