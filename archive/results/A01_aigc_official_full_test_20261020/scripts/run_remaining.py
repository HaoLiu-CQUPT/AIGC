"""One authorized A01 run, no tuning, no scheduler or additional experiments."""
from common import *
import subprocess
PYTHON='/home/researcher/miniconda3/envs/dda/bin/python'

def launch(script,args,name):
    log=(ROOT/'logs'/(name+'.log')).open('a')
    p=subprocess.Popen([PYTHON,'-B','-u',str(ROOT/'scripts'/script)]+args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    (ROOT/(name+'.pid')).write_text(str(p.pid));return p

def main():
    assert (ROOT/'audit_summary.json').exists() and (ROOT/'model_freeze.json').exists()
    subprocess.run([PYTHON,'-B','-u',str(ROOT/'scripts/freeze.py'),'images'],cwd=ROOT,check=True)
    ref=launch('references.py',[],'references')
    processes=[(det,launch('features.py',[det],'features_'+det)) for det in DETECTORS]
    assert ref.wait()==0,'Reference generation failed; inspect logs/references.log, do not refit anything'
    for det,p in processes:assert p.wait()==0,'Feature extraction failed for '+det
    audit=json.loads((ROOT/'audit_summary.json').read_text())
    reference=json.loads((ROOT/'reference_summary.json').read_text())
    if reference['reference_success']!=audit['valid_images']:
        raise RuntimeError('Reference failures need review before any TEST score/metric')
    for det in DETECTORS:
        s=json.loads((ROOT/'features'/det/'summary.json').read_text())
        if s['main_valid']!=audit['valid_images']:raise RuntimeError('Feature failures need review before TEST performance: '+det)
    subprocess.run([PYTHON,'-B','-u',str(ROOT/'scripts/freeze.py'),'performance'],cwd=ROOT,check=True)
    scores=[(det,launch('score.py',[det],'score_'+det)) for det in DETECTORS]
    for det,p in scores:assert p.wait()==0,'Scoring or external reload failed: '+det
    stats=[(det,launch('a01_statistics.py',[det],'statistics_'+det)) for det in DETECTORS]
    for det,p in stats:assert p.wait()==0,'Statistics failed: '+det
    subprocess.run([PYTHON,'-B','-u',str(ROOT/'scripts/finalize.py')],cwd=ROOT,check=True)
    print('A01_COMPUTE_AND_REMOTE_PACKAGING_COMPLETE_LOCAL_SYNC_REQUIRED',flush=True)

if __name__=='__main__':main()
