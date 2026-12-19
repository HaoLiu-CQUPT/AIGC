"""Complete the same fixed A01 after the verified host reboot."""
from common import *
import subprocess,fcntl
from run_remaining import PYTHON


def main():
    lock=(ROOT/'continuation_worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'preperformance_lock.json').exists()
    original=int((ROOT/'pipeline_original.pid').read_text())
    assert not (Path('/proc')/str(original)).exists()
    if not (ROOT/'reference_summary.json').exists():
        with (ROOT/'logs/reference_recovery.log').open('a') as log:
            child=subprocess.Popen([PYTHON,'-B','-u',str(ROOT/'scripts/recover_reference_after_interruption.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            (ROOT/'reference_recovery.pid').write_text(str(child.pid))
            assert child.wait()==0,'Reference recovery failed: inspect log, never retry attempted VAE calls'
    print('RECOVERED_REFERENCES_RESTORE_FIXED_NATIVE_CACHES',flush=True)
    os.execv(PYTHON,[PYTHON,'-B','-u',str(ROOT/'scripts/resume_resource_then_remaining.py')])


if __name__=='__main__':main()
