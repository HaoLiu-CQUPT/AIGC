import os,sys,time,subprocess
from r01_common import *
def run(script,*args):
    with (ROOT/(script+'.log')).open('a') as log:
        p=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'scripts'/script),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status=p.wait()
    if status:raise RuntimeError(f'{script} {args} failed exit {status}')
def main():
    check_lock();dump(ROOT/'pipeline_status.json',{'status':'EXTRACTING','UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    # NPR was already started after the audit. Never restart it or repeat smoke.
    pid=int(sys.argv[1])
    while not (ROOT/'npr/extraction_summary.json').exists():
        try:os.kill(pid,0)
        except ProcessLookupError:raise RuntimeError('NPR extraction exited without completion; inspect ledger before any restart')
        time.sleep(5)
    for det in ['univfd','rine4']:run('r01_extract.py',det)
    check_lock()
    dump(ROOT/'training_code_lock.json',{'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'before_any_performance':True,'original_protocol_lock_sha256':sha(ROOT/'protocol_lock.json'),'sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'scripts').glob('r01_*.py'))},'reason':'add report/reload/pipeline implementation before training; original registered code/config unchanged'})
    dump(ROOT/'pipeline_status.json',{'status':'TRAINING'})
    logs=[(ROOT/(s+'.log')).open('a') for s in ['r01_train.py','r01_lr.py']]
    procs=[subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'scripts'/s)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT) for s,log in zip(['r01_train.py','r01_lr.py'],logs)]
    statuses=[p.wait() for p in procs]
    for log in logs:log.close()
    assert statuses==[0,0],statuses
    dump(ROOT/'pipeline_status.json',{'status':'ANALYZING'});run('r01_analyze.py')
    # Set terminal pipeline status before final manifest hashes all artifacts.
    dump(ROOT/'pipeline_status.json',{'status':'FINALIZING','remaining':'model reload/read-only verification/report/hash; final completion.json is authoritative'})
    print('START_FINALIZATION',flush=True)
    run('r01_finalize.py')
    # The finalizer captured this log's SHA256; no additional output afterward.
if __name__=='__main__':
    try:main()
    except Exception as exc:
        dump(ROOT/'pipeline_failure.json',{'type':type(exc).__name__,'message':str(exc),'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
        raise
