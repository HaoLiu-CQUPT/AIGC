import fcntl
import importlib.util
import os
from pathlib import Path
import traceback

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified
from shared import METHOD, R21

spec = importlib.util.spec_from_file_location('r21_pipeline', R21/'scripts'/'pipeline.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
launch, run_group, state, task = runner.launch, runner.run_group, runner.state, runner.task


def freeze():
    catalog = []
    for detector in CFG['detectors']:
        selection = sha(ROOT/'selections'/detector/'summary.json')
        for seed in CFG['seeds']:
            relative = Path('tasks')/detector/f'{METHOD}_seed{seed}'
            result = metadata(ROOT/relative/'result.json')
            assert result['status'] == 'COMPLETE' and result['selection_sha256'] == selection
            assert result['train_images'] == 50000 and result['val_images'] == 5000
            for name, digest in result['files'].items():
                verified(ROOT/relative/name, digest)
            catalog.append(dict(result, task=relative.as_posix()))
    dump(ROOT/'model_catalog.json', catalog)
    dump(ROOT/'development_freeze.json', dict(status='FROZEN', UTC=utc(), trained_tasks=len(catalog),
                                              catalog_sha256=sha(ROOT/'model_catalog.json')))


def run_cpu(key, script, marker, arguments=()):
    if not (ROOT/marker).exists():
        state(key.upper())
        exit_code = launch(task(key, script, list(arguments), marker)).wait()
        assert exit_code == 0 and (ROOT/marker).exists(), f'{key}.log'


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dump(ROOT/'launch.json', dict(pid=os.getpid(), started_UTC=utc(), code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            run_cpu('preflight', 'preflight.py', 'preflight.json')
            jobs = [task(f'train_{d}', 'train.py', [d], f'training_summary_{d}_{METHOD}.json') for d in CFG['detectors']]
            run_group('DEVELOPMENT', jobs)
            if not (ROOT/'development_freeze.json').exists():
                state('FREEZE')
                freeze()
            run_cpu('development_report', 'report.py', 'development_completion.json', ['--development'])
            jobs = [task(f'external_{d}_{dataset}', 'evaluate.py', [d, dataset], f'evaluation/{d}/{dataset}/summary.json')
                    for dataset in CFG['datasets'] for d in CFG['detectors']]
            run_group('EXTERNAL', jobs)
            run_cpu('report', 'report.py', 'completion.json')
            state('COMPLETE')
        except Exception:
            failure = traceback.format_exc()
            dump(ROOT/'failure.json', dict(UTC=utc(), traceback=failure))
            state('FAILED', traceback=failure)
            raise


if __name__ == '__main__':
    main()
