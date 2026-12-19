from r07_common import *
import subprocess,fcntl,signal,traceback,shutil
import numpy as np

def idle(g):
    a=subprocess.check_output(['nvidia-smi','--id='+str(g),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',');return int(a[0])<300 and int(a[1])<10
def execute(script,args,key,gpu=None):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    with (ROOT/'logs'/(key+'.log')).open('ab') as log:p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=p.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    return p
def run(script,key):assert execute(script,[],key).wait()==0,key+' failed'
def group(stage,script,marker,items=None,extra=None):
    pending=[d for d in (items or CFG['detectors']) if not (ROOT/marker.format(det=d)).exists()];jobs={}
    try:
        while pending or jobs:
            for det,(p,g) in list(jobs.items()):
                code=p.poll()
                if code is not None:assert code==0,f'{stage} {det} exited {code}';del jobs[det]
            for g in CFG['gpu_pool']:
                if pending and g not in [g0 for _,g0 in jobs.values()] and idle(g):
                    det=pending.pop(0);jobs[det]=(execute(script,[str(det),*(extra or [])],stage+'_'+str(det),g),g)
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
        state('STATISTICS_PREFLIGHT');run('gen_preflight.py','statistics_preflight')
        state('CONTENT_AUDIT');run('gen_audit.py','audit')
        prerequisite=Path(CFG['r09'])
        while not (prerequisite/'completion.json').exists():
            if (prerequisite/'failure.json').exists():raise RuntimeError('R09 prerequisite failed; no GenImage model inference started')
            state('WAITING_R09',reason='all DDA/NPR development models frozen and serialize shared GPU phases');time.sleep(20)
        assert json.loads((prerequisite/'completion.json').read_text())['status']=='COMPLETE'
        state('FREEZE_ALL_MODELS');run('gen_freeze.py','freeze')
        assert shutil.disk_usage(ROOT).free>100*1024**3,'disk reserve insufficient'
        group('R21_REFERENCES','gen_references.py','reference_summary_{det}.json',items=[0,1],extra=['2'])
        rs=[r for p in sorted((ROOT/'reference_shards').glob('*.jsonl')) for r in rows(p)];rr=rows(ROOT/'data_manifest.jsonl');assert [r['id'] for r in rs]==[r['id'] for r in rr];assert all(r['reference_ok'] for r in rs)
        (ROOT/'inference_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8');dump(ROOT/'reference_lock.json',dict(inference_manifest_sha256=sha(ROOT/'inference_manifest.jsonl'),source_manifest_sha256=sha(ROOT/'data_manifest.jsonl'),rows=len(rs)))
        group('SMOKE','gen_extract.py','smoke/{det}/completion.json',extra=['--smoke'])
        for det in CFG['detectors']:
            m=json.loads((ROOT/'smoke'/det/'completion.json').read_text());assert m['valid']==m['N'] and not m['failures']
        dump(ROOT/'preflight.json',dict(status='PASSED',real_image_all_detector_head_replay=True,all_12_qualities=True,all_frozen=True,strict_probability_05=True))
        group('FEATURE_EXTRACTION','gen_extract.py','features/{det}/completion.json')
        valid=np.ones(len(rr),bool)
        for det in CFG['detectors']:valid&=np.load(ROOT/'features'/det/'valid.npy')
        bad={r['component_id'] for r,v in zip(rr,valid) if not v};valid&=np.array([r['component_id'] not in bad for r in rr]);np.save(ROOT/'common_valid.npy',valid)
        (ROOT/'new_processing_exclusions.jsonl').write_text(''.join(json.dumps(dict(r,reason='any_detector_processing_failure_in_content_component'))+'\n' for r,v in zip(rr,valid) if not v),encoding='utf-8');dump(ROOT/'common_valid_summary.json',dict(total=len(rr),valid=int(valid.sum()),new_excluded=int((~valid).sum()),failed_content_components=len(bad),same_samples_all_six_detectors_methods=True));assert valid.mean()>=CFG['minimum_common_coverage'],'common coverage below preregistered 99%; investigate'
        group('EVALUATING','gen_evaluate.py','external/{det}/summary.json');state('REPORT');run('gen_report.py','report');state('INDEPENDENT_REVIEW');run('independent_review.py','review')
        completion=json.loads((ROOT/'completion.json').read_text());completion.update(status='COMPLETE',review='PASSED');dump(ROOT/'completion.json',completion);state('COMPLETE',review='PASSED',models=54)
    except Exception as e:dump(ROOT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));state('FAILED',error=str(e));raise
if __name__=='__main__':main()
