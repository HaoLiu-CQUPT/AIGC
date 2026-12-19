import fcntl
import importlib.util
import sys
import traceback

from selector_study import BASE, CFG, ROOT, lock, report
from r07_common import dump, sha, utc


def main():
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock()
        dump(ROOT/'launch.json', dict(UTC=utc(), code_sha256=sha(ROOT/'code_lock.json')))
        specification = importlib.util.spec_from_file_location('r23_scheduler', BASE/'scripts/pipeline_support.py')
        scheduler = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(scheduler)
        scheduler.ROOT = ROOT
        scheduler.CFG = CFG
        try:
            scheduler.fits()
            scheduler.status('REPORT')
            report()
            scheduler.status('DEVELOPMENT_COMPLETE')
        except Exception:
            error = traceback.format_exc()
            dump(ROOT/'failure.json', dict(traceback=error, UTC=utc()))
            scheduler.status('FAILED', traceback=error)
            raise


if __name__ == '__main__':
    sys.exit(main())
