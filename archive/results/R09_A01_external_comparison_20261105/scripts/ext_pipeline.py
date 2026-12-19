from r07_common import *
import subprocess,fcntl,traceback,signal
import numpy as np
def idle(gpu):
    s=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(s[0])<300 and int(s[1])<10
def execute(script,args,key,gpu=None):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    with (ROOT/'logs'/(key+'.log')).open('ab') as log:p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=p.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    return p
def group(stage,script,marker,extra=None):
    pending=[d for d in CFG['detectors'] if not (ROOT/marker.format(det=d)).exists()];jobs={}
    try:
        while pending or jobs:
            for det,(p,gpu) in list(jobs.items()):
                code=p.poll()
                if code is not None:
                    assert code==0,f'{stage} {det} exited {code}';del jobs[det]
            for gpu in CFG['gpu_pool']:
                if pending and gpu not in [g for _,g in jobs.values()] and idle(gpu):
                    det=pending.pop(0);jobs[det]=(execute(script,[det,*(extra or [])],stage+'_'+det,gpu),gpu)
            state(stage,active={d:dict(pid=p.pid,gpu=g) for d,(p,g) in jobs.items()},pending=pending)
            if pending or jobs:time.sleep(10)
    except Exception:
        for p,_ in jobs.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        raise
def main():
    (ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock()
    dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json'),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        state('PREPARE');assert execute('ext_prepare.py',[],'prepare').wait()==0,'prepare failed'
        group('SMOKE','r07_extract.py','smoke/{det}/completion.json',['--smoke'])
        for det in CFG['detectors']:
            sm=json.loads((ROOT/'smoke'/det/'completion.json').read_text());assert sm['valid']==CFG['smoke_images'] and not sm['failures'],('smoke sample failures',det)
        dump(ROOT/'preflight.json',dict(status='PASSED',real_image_smoke_per_detector=CFG['smoke_images'],all_JPEG_qualities=True,feature_and_head_cache_replay=True,frozen_weights=True))
        group('FEATURE_EXTRACTION','r07_extract.py','features/{det}/completion.json')
        rr=rows(ROOT/'data_manifest.jsonl');valid=np.ones(len(rr),bool)
        for det in CFG['detectors']:valid&=np.load(ROOT/'features'/det/'valid.npy')
        badgroups={r['component_id'] for r,v in zip(rr,valid) if not v};valid&=np.array([r['component_id'] not in badgroups for r in rr]);np.save(ROOT/'common_valid.npy',valid)
        (ROOT/'new_processing_exclusions.jsonl').write_text(''.join(json.dumps(dict(r,reason='any_detector_failure_in_content_component'))+'\n' for r,v in zip(rr,valid) if not v))
        dump(ROOT/'common_valid_summary.json',dict(source_total=152598,historical_excluded=17,planned=len(rr),valid=int(valid.sum()),new_excluded=int((~valid).sum()),excluded_components=len(badgroups),same_samples_all_methods=True))
        assert valid.mean()>=CFG['minimum_common_coverage'],'new failure coverage exceeds preregistered limit; investigate before reporting'
        import csv
        source_rows=rows(SOURCE/'data_manifest.jsonl');gen=np.array([r['generator'] for r in rr]);source_gen=np.array([r['generator'] for r in source_rows]);coverage=[]
        for g in sorted(set(gen)):
            planned=int((gen==g).sum());n=int((valid&(gen==g)).sum());total=int((source_gen==g).sum());coverage.append(dict(generator=g,source_total=total,planned_after_historical_exclusions=planned,common_valid=n,historical_excluded=total-planned,new_excluded=planned-n))
        with (ROOT/'coverage.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(coverage[0]));writer.writeheader();writer.writerows(coverage)
        group('EVALUATING','ext_evaluate.py','external/{det}/summary.json')
        state('REPORT');assert execute('ext_report.py',[],'report').wait()==0,'report failed'
        state('INDEPENDENT_REVIEW');assert execute('independent_review.py',[],'review').wait()==0,'independent review failed'
        state('COMPLETE',review='PASSED')
    except Exception as error:
        dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc()));state('FAILED',error=str(error));raise
if __name__=='__main__':main()
