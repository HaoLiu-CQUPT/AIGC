import os,time,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    pid=int(sys.argv[1]);print('WAIT_EXTRACTION_PID',pid,flush=True)
    while not (ROOT/'extraction_summary.json').exists():
        try:os.kill(pid,0)
        except ProcessLookupError:raise RuntimeError('extraction exited without complete verified cache')
        time.sleep(5)
    for script in ['r00_train.py','r00_analyze.py','r00_finalize.py']:
        print('RUN',script,flush=True)
        with (ROOT/(script+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    # Nothing is written after finalization, so the artifact manifest remains stable.
if __name__=='__main__':main()
