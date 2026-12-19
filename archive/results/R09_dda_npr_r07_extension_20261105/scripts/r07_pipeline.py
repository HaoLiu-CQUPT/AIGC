from r07_common import *
import subprocess,fcntl,traceback
import numpy as np

def idle(gpu):
    s=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(s[0])<300 and int(s[1])<10
def execute(script,args,key,gpu=None):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);log.close()
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=p.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    return p
def group(stage,script,marker):
    pending=[d for d in CFG['detectors'] if not (ROOT/marker.format(det=d)).exists()];jobs={}
    try:
        while pending or jobs:
            for det,(p,gpu) in list(jobs.items()):
                code=p.poll()
                if code is not None:
                    assert code==0,f'{stage} {det} exited {code}';del jobs[det]
            for gpu in CFG['gpu_pool']:
                if pending and gpu not in [g for _,g in jobs.values()] and idle(gpu):
                    det=pending.pop(0);jobs[det]=(execute(script,[det],stage+'_'+det,gpu),gpu)
            state(stage,active={d:dict(pid=p.pid,gpu=g) for d,(p,g) in jobs.items()},pending=pending)
            if pending or jobs:time.sleep(10)
    except Exception:
        for p,_ in jobs.values():p.wait()
        raise

def main():
    (ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock()
    dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json'),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        state('PREPARE');assert execute('r07_prepare.py',[],'prepare').wait()==0,'prepare failed'
        state('PREFLIGHT');assert execute('r07_preflight.py',[],'preflight').wait()==0,'preflight failed'
        prerequisite=Path(CFG['prerequisite'])
        while not (prerequisite/'completion.json').exists():
            if (prerequisite/'failure.json').exists():raise RuntimeError('R06 prerequisite failed; R07 GPU work not started')
            state('WAITING_R06',reason='serialize GPU phases to avoid shared-resource launch races',next_stage='FEATURE_EXTRACTION');time.sleep(15)
        assert json.loads((prerequisite/'completion.json').read_text())['status']=='COMPLETE'
        group('SMOKE','r07_smoke_worker.py','smoke/{det}/completion.json')
        group('FEATURE_EXTRACTION','r07_extract.py','features/{det}/completion.json')
        rr=rows(ROOT/'data_manifest.jsonl');valid=np.ones(len(rr),bool)
        for det in CFG['detectors']:valid&=np.load(ROOT/'features'/det/'valid.npy')
        badgroups={r['content_group'] for r,v in zip(rr,valid) if not v};valid&=np.array([r['content_group'] not in badgroups for r in rr]);np.save(ROOT/'common_valid.npy',valid)
        exclusions=[dict(r,exclusion_reason='any_detector_JPEG_failure_in_content_group') for r,v in zip(rr,valid) if not v]
        (ROOT/'processing_exclusions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in exclusions))
        dump(ROOT/'common_valid_summary.json',dict(total=len(rr),valid=int(valid.sum()),excluded=int((~valid).sum()),excluded_groups=len(badgroups),role_counts={role:int(sum(v and r['role']==role for r,v in zip(rr,valid))) for role in ['train','validation']},same_samples_all_detectors_variants=True))
        group('TRAINING','r07_train.py','training_summary_{det}.json')
        state('DEVELOPMENT_REPORT');assert execute('r07_report.py',[],'report').wait()==0,'report failed'
        state('DEVELOPMENT_OLD_FRAMEWORK_REPLAY');group('DEVELOPMENT_OLD_FRAMEWORK_REPLAY','old_validation.py','old_validation/{det}/summary.json')
        state('A01_EXTERNAL_RUNNING');assert execute('r09_external_worker.py',[],'A01_pipeline').wait()==0,'A01 pipeline failed'
        dump(ROOT/'completion.json',dict(status='COMPLETE',training_tasks=12,external=str(Path(CFG['external_phase']))));state('COMPLETE',training_tasks=12)
    except Exception as error:
        dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc()));state('FAILED',error=str(error));raise
if __name__=='__main__':main()
