"""Run the frozen Synthbuster evaluation on available YL3 GPUs."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from r07_common import CFG, ROOT, dump, lock, rows, sha, state
from audit import GENERATORS, SYNTH, read, write_rows


def idle(gpu):
    values = subprocess.check_output(['nvidia-smi', '--id='+str(gpu),
        '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    memory, utilization = map(int, values.strip().split(','))
    return memory < 300 and utilization < 10


def launch(script, args, key, gpu=None):
    env = os.environ.copy()
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with (ROOT/'logs'/f'{key}.log').open('ab') as log:
        return subprocess.Popen([sys.executable, '-u', str(ROOT/'scripts'/script), *map(str,args)],
                                env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)


def run(script, args=()):
    assert launch(script, args, Path(script).stem).wait() == 0, f'{script} failed, see its log'


def group(stage, script, names, marker, extra=(), gpu_limit=None):
    pending = [name for name in names if not (ROOT/marker.format(name=name)).exists()]
    active = {}
    try:
        while pending or active:
            for name, (p, gpu) in list(active.items()):
                code = p.poll()
                if code is not None:
                    assert code == 0 and (ROOT/marker.format(name=name)).exists(), (stage, name, code)
                    del active[name]
            for gpu in CFG['gpu_pool']:
                if gpu_limit is not None and len(active) >= gpu_limit:
                    break
                if pending and gpu not in [g for _, g in active.values()] and idle(gpu):
                    name = pending.pop(0)
                    active[name] = (launch(script, (name, *extra), f'{stage}_{name}', gpu), gpu)
            state(stage, active={name:dict(pid=p.pid,gpu=gpu) for name,(p,gpu) in active.items()},
                  pending=pending)
            if pending or active:
                time.sleep(8)
    finally:
        for p, _ in active.values():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)


def references():
    workers = len(CFG['gpu_pool'])
    group('R21_REFERENCES', 'gen_references.py', range(workers),
          'reference_summary_{name}.json', extra=(workers,))
    source = rows(ROOT/'data_manifest.jsonl')
    reconstructed = [r for path in sorted((ROOT/'reference_shards').glob('*.jsonl')) for r in rows(path)]
    assert [r['id'] for r in reconstructed] == [r['id'] for r in source]
    assert all(r['reference_ok'] for r in reconstructed)
    target = ROOT/'inference_manifest.jsonl'
    write_rows(target, reconstructed)
    dump(ROOT/'reference_lock.json', dict(inference_manifest_sha256=sha(target), rows=len(source)))


def common_valid():
    manifest = rows(ROOT/'data_manifest.jsonl')
    valid = np.logical_and.reduce([np.load(ROOT/'features'/det/'valid.npy') for det in CFG['detectors']])
    bad = {r['prompt_id'] for r,v in zip(manifest,valid) if not v}
    valid &= np.array([r['prompt_id'] not in bad for r in manifest])
    write_rows(ROOT/'processing_exclusions.jsonl', (r for r,v in zip(manifest,valid) if not v))
    target = ROOT/'common_valid.npy'
    np.save(target,valid)
    dump(ROOT/'common_valid_summary.json',dict(total=len(valid),valid=int(valid.sum()),
                                              processing_exclusions=int((~valid).sum()),sha256=sha(target)))


def main():
    handle = (ROOT/'pipeline.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock()
    dump(ROOT/'launch.json', dict(pid=os.getpid(), code_lock_sha256=sha(ROOT/'code_lock.json')))
    try:
        state('FREEZE_AND_VERIFY_SYNTHBUSTER')
        run('freeze.py')
        run('audit.py', ('--fake',))
        archive = SYNTH/'downloads/real_RAISE_1k.zip'
        while not archive.is_file():
            state('WAITING_RAISE_1K', expected=str(archive))
            time.sleep(12)
        state('CONTENT_AUDIT')
        if not (ROOT/'audit_summary.json').exists():
            run('audit.py')
        references()
        group('SMOKE', 'gen_extract.py', CFG['detectors'], 'smoke/{name}/completion.json', ('--smoke',))
        for det in CFG['detectors']:
            smoke = read(ROOT/'smoke'/det/'completion.json')
            assert smoke['N'] == smoke['valid'] and smoke['model_unchanged']
        group('FEATURE_EXTRACTION', 'gen_extract.py', CFG['detectors'], 'features/{name}/completion.json')
        common_valid()
        group('EVALUATION', 'evaluate.py', CFG['detectors'], 'evaluation/{name}/summary.json')
        state('REPORT')
        run('report.py')
        state('COMPLETE')
    except Exception as error:
        dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc()))
        state('FAILED', error=str(error))
        raise


if __name__ == '__main__':
    main()
