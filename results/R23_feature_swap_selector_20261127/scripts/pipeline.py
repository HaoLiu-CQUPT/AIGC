import fcntl
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config.json').read_text())
UP = ROOT.with_name(CFG['upstream'])
sys.path.append(str(UP/'scripts'))

from pipeline_support import fits, status
from selector_study import lock, summarize


def main():
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from r07_common import dump, sha, utc
        lock()
        dump(ROOT/'launch.json', dict(UTC=utc(), code_sha256=sha(ROOT/'code_lock.json')))
        try:
            fits()
            status('REPORT')
            summarize()
            status('DEVELOPMENT_COMPLETE')
        except Exception:
            dump(ROOT/'failure.json', dict(traceback=traceback.format_exc(), UTC=utc()))
            status('FAILED', traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
