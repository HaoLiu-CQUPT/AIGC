import fcntl
import importlib.util
import os
import time
import traceback

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified
from shared import METHOD, R21
from prepare import lock_for

import numpy as np

spec = importlib.util.spec_from_file_location('r21_pipeline', R21/'scripts'/'pipeline.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
launch, run_group, state, task = runner.launch, runner.run_group, runner.state, runner.task


def wait_for_pilot():
    for name, digest in metadata(ROOT/'pilot_code_lock.json')['files'].items():
        verified(ROOT/name, digest)
    pid = (ROOT/'pilot.pid').read_text().strip()
    from pathlib import Path
    cmdline = Path('/proc')/pid/'cmdline'
    while True:
        pilot = metadata(ROOT/'pilot_status.json') if (ROOT/'pilot_status.json').exists() else {}
        if pilot.get('stage') == 'PILOT_COMPLETE':
            break
        alive = cmdline.exists() and b'pilot_pipeline.py' in cmdline.read_bytes()
        if not alive:
            if metadata(ROOT/'pilot_status.json')['stage'] == 'PILOT_COMPLETE':
                break
            raise RuntimeError(f'R29 pilot stopped. Inspect pilot_status.json: {pilot}')
        state('WAITING_FOR_PILOT', pilot=pilot)
        time.sleep(8)
    selection = {}
    indices = None
    for detector in CFG['detectors']:
        info, signature = lock_for(detector)
        with np.load(ROOT/'pilot'/detector/'curves.npz') as saved:
            if indices is None:
                indices = saved['index']
            assert np.array_equal(saved['index'], indices)
            assert np.array_equal(saved['label'], np.tile([0, 1], CFG['pilot_groups']))
        selection[detector] = dict(d=info['d'], q=info['initial_quality'], qualities=info['qualities'], sha256=signature)
    dump(ROOT/'selection_freeze.json', dict(status='FROZEN', UTC=utc(), selection=selection))


def freeze_models():
    catalog = []
    selection = metadata(ROOT/'selection_freeze.json')['selection']
    for detector in CFG['detectors']:
        for seed in CFG['seeds']:
            relative = ROOT/'tasks'/detector/f'{METHOD}_seed{seed}'
            result = metadata(relative/'result.json')
            assert result['status'] == 'COMPLETE' and result['selection_sha256'] == selection[detector]['sha256']
            assert (result['train_images'], result['val_images']) == (50000, 5000)
            for name, digest in result['files'].items():
                verified(relative/name, digest)
            catalog.append(dict(result, task=relative.relative_to(ROOT).as_posix()))
    dump(ROOT/'model_catalog.json', catalog)
    dump(ROOT/'development_freeze.json', dict(status='FROZEN', UTC=utc(), trained_tasks=len(catalog),
                                              catalog_sha256=sha(ROOT/'model_catalog.json'),
                                              selection_sha256=sha(ROOT/'selection_freeze.json')))


def report(marker, *args):
    if not (ROOT/marker).exists():
        state('DEVELOPMENT_REPORT' if args else 'REPORT')
        process = launch(task('development_report' if args else 'report', 'report.py', list(args), marker))
        assert process.wait() == 0 and (ROOT/marker).exists()


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dump(ROOT/'launch.json', dict(pid=os.getpid(), UTC=utc(), code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            if not (ROOT/'selection_freeze.json').is_file():
                wait_for_pilot()
            training = [task(f'train_{d}', 'train.py', [d], f'training_summary_{d}_{METHOD}.json')
                        for d in CFG['detectors']]
            run_group('DEVELOPMENT', training)
            if not (ROOT/'development_freeze.json').is_file():
                freeze_models()
            report('development_completion.json', '--development')
            external = [task(f'external_{d}_{ds}', 'evaluate.py', [d, ds], f'evaluation/{d}/{ds}/summary.json')
                        for ds in CFG['datasets'] for d in CFG['detectors']]
            run_group('EXTERNAL', external)
            report('completion.json')
            state('COMPLETE')
        except Exception:
            failure = traceback.format_exc()
            dump(ROOT/'failure.json', dict(UTC=utc(), traceback=failure))
            state('FAILED', traceback=failure)
            raise


if __name__ == '__main__':
    main()
