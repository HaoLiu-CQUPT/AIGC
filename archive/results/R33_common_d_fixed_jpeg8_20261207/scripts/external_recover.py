"""Apply the aligned replay repair once the first scoring controller drains."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import py_compile
import shutil
import sys


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, text):
    temporary = path.with_suffix('.recovery.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def main():
    version = json.loads((STAGE/'revision.json').read_text())
    payload = STAGE/'external_fixed.py'
    assert sha(payload) == version['replacement_sha256']
    lock = ROOT/'external_code_lock.json'
    target = ROOT/'scripts/external_fixed.py'
    relative = target.relative_to(ROOT).as_posix()
    with (ROOT/'external_start.lock').open('a') as start, (ROOT/'external_pipeline.lock').open('a') as pipeline:
        fcntl.flock(start, fcntl.LOCK_EX)
        print('Waiting for the original external controller to drain', flush=True)
        fcntl.flock(pipeline, fcntl.LOCK_EX)
        if (ROOT/'completion.json').exists():
            return
        assert sha(ROOT/'development_freeze.json') == version['development_freeze_sha256']
        assert sha(lock) == version['original_code_lock_sha256']
        code = json.loads(lock.read_text())
        assert sha(target) == code['files'][relative]
        shutil.copyfile(lock, STAGE/'prior_external_code_lock.json')
        shutil.copyfile(target, STAGE/'prior_external_fixed.py')
        previous_failure = ROOT/'external_failure.json'
        if previous_failure.exists():
            previous_failure.replace(STAGE/'prior_external_failure.json')
        write(target, payload.read_text(encoding='utf-8'))
        assert sha(target) == version['replacement_sha256']
        py_compile.compile(str(target), doraise=True)
        code['files'][relative] = sha(target)
        write(lock, json.dumps(code, indent=2)+'\n')
        write(ROOT/'external.pid', str(os.getpid()))
    print('Restarting from the previously verified external shards', flush=True)
    path = ROOT/'scripts/external_pipeline.py'
    os.execv(sys.executable, [sys.executable, '-u', str(path)])


if __name__ == '__main__':
    main()
