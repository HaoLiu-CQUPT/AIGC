"""Dependency wait for this single A01; no new experiments or image retries."""
from pathlib import Path
import os,time,json,fcntl

ROOT=Path('/srv/aigc/DDA_data/eval/results/A01_aigc_official_full_test_20261020')
PYTHON='/home/researcher/miniconda3/envs/dda/bin/python'


def alive(pid):
    path=Path('/proc')/str(pid)/'stat'
    try:
        text=path.read_text();return text[text.rfind(')')+2:].split()[0]!='Z'
    except FileNotFoundError:return False


def main():
    lock=(ROOT/'continuation_worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'preperformance_lock.json').exists()
    original=int((ROOT/'pipeline_original.pid').read_text())
    reference=int((ROOT/'references.pid').read_text())
    while (Path('/proc')/str(original)).exists() or not (ROOT/'reference_summary.json').exists():
        if not (ROOT/'reference_summary.json').exists() and not alive(reference):
            raise RuntimeError('REFERENCE_ENDED_WITHOUT_SUMMARY: review partial cache; never blindly retry VAE')
        print('A01_DEPENDENCY_WAIT_ONLY',time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'reference_summary', (ROOT/'reference_summary.json').exists(),'original_driver',alive(original),flush=True)
        time.sleep(45)
    summary=json.loads((ROOT/'reference_summary.json').read_text())
    assert summary['N']==152598 and summary['VAE_attempts']<=summary['N']
    print('REFERENCE_STAGE_FINISHED_RESTORE_FIXED_NATIVE_CACHES',flush=True)
    os.execv(PYTHON,[PYTHON,'-B','-u',str(ROOT/'scripts/resume_resource_then_remaining.py')])


if __name__=='__main__':main()
