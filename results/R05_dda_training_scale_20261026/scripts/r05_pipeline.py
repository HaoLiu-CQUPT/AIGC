from r05_common import *
import subprocess,signal,traceback
import numpy as np
PY=sys.executable
def idle(gpu):
    data=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(data[0])<300 and int(data[1])<15
def start(script,args,gpu,key):
    while gpu is not None and not idle(gpu):
        state('waiting_resource',gpu=gpu,next_worker=key);time.sleep(20)
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    log=(ROOT/'logs'/(key+'.log')).open('ab');p=subprocess.Popen([PY,'-u',str(ROOT/'scripts'/script),*map(str,args)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True)
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=p.pid,physical_gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    (ROOT/(key+'.pid')).write_text(str(p.pid));return p
def run_group(specs,stage):
    jobs={};pending=list(specs);assigned={}
    try:
        while jobs or pending:
            for key,p in list(jobs.items()):
                rc=p.poll()
                if rc is None:continue
                if rc!=0:raise RuntimeError(f'{key} exited {rc}; inspect logs/{key}.log')
                del jobs[key];del assigned[key]
            for item in list(pending):
                key,script,args,preferred=item
                candidates=[preferred,*[g for g in [4,5,6,7] if g!=preferred]]
                available=[g for g in candidates if g not in assigned.values() and idle(g)]
                if available:
                    gpu=available[0];jobs[key]=start(script,args,gpu,key);assigned[key]=gpu;pending.remove(item)
            info={}
            if stage=='references':
                complete=list((ROOT/'reference_shards').glob('*.jsonl'));info['shards_complete']=len(complete)
                info['shards_total']=math.ceil(json.loads((ROOT/'audit_summary.json').read_text())['eligible_images']/SHARD)
            elif stage in ['features','training']:
                for det in CONFIG['detectors']:
                    p=ROOT/'features'/det/'progress.json' if stage=='features' else ROOT/f'training_progress_{det}.json'
                    if p.exists():info[det]=json.loads(p.read_text())
            state(stage,active_workers=list(jobs),pending_workers=[r[0] for r in pending],physical_assignments=assigned,progress=info)
            if jobs or pending:time.sleep(20)
    except Exception:
        for p in jobs.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        raise
def common_valid():
    rr=rows(ROOT/'data_manifest.jsonl');valid=np.ones(len(rr),bool)
    for det in CONFIG['detectors']:
        p=ROOT/'features'/det;assert json.loads((p/'summary.json').read_text())['status']=='COMPLETE'
        valid&=np.load(p/'valid.npy')
    bad={r['content_group'] for r,v in zip(rr,valid) if not v}
    valid&=np.array([r['content_group'] not in bad for r in rr]);np.save(ROOT/'common_valid.npy',valid)
    write_rows(ROOT/'processing_exclusions.jsonl',[{**r,'exclusion_reason':'any_detector_or_reference_failure_in_content_group'} for r,v in zip(rr,valid) if not v])
    info=dict(total_images=len(rr),valid_images=int(valid.sum()),excluded_images=int((~valid).sum()),excluded_content_groups=len(bad),same_for_all_detectors=True)
    dump(ROOT/'common_valid_summary.json',info)
def main():
    import fcntl
    (ROOT/'logs').mkdir(exist_ok=True);lock=(ROOT/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_lock();dump(ROOT/'launch.json',dict(pid=os.getpid(),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),code_lock_sha256=sha(ROOT/'code_lock.json'),config_sha256=sha(ROOT/'config.json')))
    try:
        while not (ROOT/'audit_summary.json').exists():
            pid=(ROOT/'audit.pid').read_text().strip()
            if not Path('/proc',pid).exists():raise RuntimeError('Audit stopped before completion; inspect logs/audit.log')
            time.sleep(10)
        while not (ROOT/'smoke_passed.json').exists():
            if (ROOT/'smoke_failed.json').exists():raise RuntimeError('Preflight smoke failed; inspect smoke logs')
            state('waiting_preflight');time.sleep(10)
        if not all((ROOT/f'reference_summary_{i}.json').exists() for i in range(4)):
            run_group([(f'references_{i}','r05_references.py',[i,4],gpu) for i,gpu in enumerate(CONFIG['devices']['vae'])],'references')
        if not all((ROOT/'features'/d/'summary.json').exists() for d in CONFIG['detectors']):
            run_group([(f'features_{d}','r05_features.py',[d],CONFIG['devices'][d]) for d in CONFIG['detectors']],'features')
        common_valid()
        if not all((ROOT/f'training_summary_{d}.json').exists() for d in CONFIG['detectors']):
            run_group([(f'training_{d}','r05_train.py',[d],CONFIG['devices'][d]) for d in CONFIG['detectors']],'training')
        dump(ROOT/'selection_freeze.json',dict(UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source='DDA development only; primary scale fixed in config before performance',primary_scale=CONFIG['primary_train_target'],sha256={str(p.relative_to(ROOT)):sha(p) for det in CONFIG['detectors'] for p in (ROOT/'tasks'/det).glob('*/result.json')},native_calibration_sha256={det:sha(ROOT/f'native_calibration_{det}.json') for det in CONFIG['detectors']}))
        if not all((ROOT/'external'/d/'summary.json').exists() for d in CONFIG['detectors']):
            run_group([(f'external_{d}','r05_external.py',[d],CONFIG['devices'][d]) for d in CONFIG['detectors']],'external')
        p=start('r05_report.py',[],None,'report');assert p.wait()==0,'Report failed; inspect logs/report.log'
    except Exception as e:
        dump(ROOT/'pipeline_failure.json',dict(error=type(e).__name__+': '+str(e),traceback=traceback.format_exc(),UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));state('FAILED',error=str(e));raise
if __name__=='__main__':main()
