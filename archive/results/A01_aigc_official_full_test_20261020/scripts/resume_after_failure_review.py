"""Finish this same fixed A01 after the original driver stops on coverage guard."""
from common import *
import subprocess
from run_remaining import launch,PYTHON


def main():
    # The original guard and its traceback remain in logs/pipeline.log.
    original=int((ROOT/'pipeline_original.pid').read_text())
    assert not (Path('/proc')/str(original)).exists(),'Do not run two pipeline drivers'
    assert not (ROOT/'preperformance_lock.json').exists()
    assert (ROOT/'reference_summary.json').exists()
    for det in DETECTORS:
        while not (ROOT/'features'/det/'summary.json').exists():
            pid=int((ROOT/('features_'+det+'.pid')).read_text())
            assert (Path('/proc')/str(pid)).exists(),'Feature worker ended without a summary: '+det
            time.sleep(5)
    subprocess.run([PYTHON,'-B','-u',str(ROOT/'scripts/review_processing_failures.py')],cwd=ROOT,check=True)
    subprocess.run([PYTHON,'-B','-u',str(ROOT/'scripts/freeze.py'),'performance'],cwd=ROOT,check=True)
    # Scheduling only: avoid returning to the demonstrated host memory pressure.
    # Every fixed condition and the identical frozen bootstrap draws remain.
    for det in DETECTORS:
        p=launch('score.py',[det],'score_'+det)
        assert p.wait()==0,'Scoring or external reload failed: '+det
    for det in DETECTORS:
        p=launch('a01_statistics.py',[det],'statistics_'+det)
        assert p.wait()==0,'Statistics failed: '+det
    subprocess.run([PYTHON,'-B','-u',str(ROOT/'scripts/finalize.py')],cwd=ROOT,check=True)
    print('A01_COMPUTE_AND_REMOTE_PACKAGING_COMPLETE_LOCAL_SYNC_REQUIRED',flush=True)


if __name__=='__main__':main()
