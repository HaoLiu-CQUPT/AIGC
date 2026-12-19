"""Wait for development selection, then run the frozen six-dataset comparison."""

import fcntl
from pathlib import Path
import time
import traceback

from r07_common import ROOT, dump, lock, metadata, utc, sha
from pipeline import runner
from external_sources import DATASETS, DISPLAY, EXPECTED, comparison_inputs, external_lock


def state(stage, **fields):
    dump(ROOT/'external_status.json', dict(stage=stage, UTC=utc(), **fields))


def wait_for_development():
    while not (ROOT/'development_freeze.json').exists():
        pid = (ROOT/'pipeline.pid').read_text().strip()
        process = Path('/proc')/pid/'cmdline'
        status = metadata(ROOT/'status.json')
        if not process.exists() or b'/scripts/pipeline.py' not in process.read_bytes():
            if (ROOT/'development_freeze.json').exists():
                break
            if status['stage'] == 'DEVELOPMENT_FAILED':
                state('BLOCKED_BY_DEVELOPMENT', development=status['stage'])
            else:
                state('WAITING_FOR_DEVELOPMENT_RESTART', development=status['stage'])
        else:
            state('WAITING_FOR_DEVELOPMENT_FREEZE', development=status['stage'])
        time.sleep(20)
    document = metadata(ROOT/'development_freeze.json')
    assert document['status'] == 'FROZEN'
    return sha(ROOT/'development_freeze.json')


def run_report(dataset):
    marker = 'completion.json' if dataset == 'all' else f'reports/{dataset}/completion.json'
    if not (ROOT/marker).exists():
        state('AGGREGATING', dataset=dataset)
        process = runner.launch(runner.task(f'external_report_{dataset}', 'external_report.py', [dataset], marker))
        assert process.wait() == 0 and (ROOT/marker).is_file(), f'report failed: {dataset}'


def main():
    lock()
    external_lock()
    with (ROOT/'external_pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            freeze = wait_for_development()
            runner.state = state
            weighting = dict(dda=2.55, fatformer=2.5, univfd=1, rine4=1, c2pclip=1)
            pairs = sorted(((ds, d) for ds in DATASETS for d in DISPLAY),
                           key=lambda pair:EXPECTED[pair[0]]*weighting[pair[1]], reverse=True)
            work = [runner.task(f'fixed_{ds}_{d}', 'external_fixed.py', [ds,d], f'evaluation/{ds}/{d}/summary.json')
                    for ds,d in pairs]
            runner.run_group('SCORING', work)
            for dataset in DATASETS:
                run_report(dataset)
            run_report('all')
            state('COMPLETE', development_freeze_sha256=freeze)
        except Exception:
            error = traceback.format_exc()
            dump(ROOT/'external_failure.json',dict(UTC=utc(),traceback=error))
            state('FAILED', traceback=error)
            raise


if __name__ == '__main__':
    import sys

    if sys.argv[1:] == ['--check-sources']:
        external_lock()
        for dataset in DATASETS:
            records, indices, references, receipt, _, _ = comparison_inputs(dataset, 'c2pclip')
            print(dataset, len(records), len(indices), len(references), receipt['manifest_sha256'], flush=True)
    else:
        main()
