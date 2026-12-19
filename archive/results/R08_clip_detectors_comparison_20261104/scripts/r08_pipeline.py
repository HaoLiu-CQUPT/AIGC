from r07_common import *
import subprocess,fcntl,traceback
import numpy as np

def idle(gpu):
    s=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(s[0])<300 and int(s[1])<10

def execute(script,args,key,gpu=None):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['CUDA_VISIBLE_DEVICES']='' if gpu is None else str(gpu)
    with (ROOT/'logs'/(key+'.log')).open('ab') as log:
        process=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    with (ROOT/'resource_allocations.jsonl').open('a') as f:f.write(json.dumps(dict(worker=key,pid=process.pid,gpu=gpu,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')
    return process

def ready(det):
    name='fatformer_4class' if det=='fatformer' else 'c2p_clip_20240901'
    return all((ROOT/'weights'/(name+suffix)).exists() for suffix in ['.pth','.json'])

def group(stage,script,marker,extra=None,weights=False):
    pending=[d for d in CFG['detectors'] if not (ROOT/marker.format(det=d)).exists()];jobs={}
    while pending or jobs:
        for det,(p,gpu) in list(jobs.items()):
            code=p.poll()
            if code is not None:
                assert code==0,f'{stage} {det} exited {code}; see logs/{stage}_{det}.log';del jobs[det]
        eligible=[d for d in pending if not weights or ready(d)]
        for gpu in CFG['gpu_pool']:
            if eligible and gpu not in [g for _,g in jobs.values()] and idle(gpu):
                det=eligible.pop(0);pending.remove(det);jobs[det]=(execute(script,[det,*(extra or [])],stage+'_'+det,gpu),gpu)
        waiting=[d for d in pending if weights and not ready(d)]
        state(stage if jobs or not waiting else 'WAITING_OFFICIAL_WEIGHTS',next_stage=stage,active={d:dict(pid=p.pid,gpu=g) for d,(p,g) in jobs.items()},pending=pending,waiting_weights=waiting)
        if pending or jobs:time.sleep(10)

def common(scope):
    rr=rows(ROOT/(scope+'_manifest.jsonl'));valid=np.ones(len(rr),bool)
    for det in CFG['detectors']:valid&=np.load(ROOT/(scope+'_features')/det/'valid.npy')
    key='content_group' if scope=='development' else 'component_id';bad={r[key] for r,v in zip(rr,valid) if not v};valid&=np.array([r[key] not in bad for r in rr]);np.save(ROOT/('common_valid.npy' if scope=='development' else 'external_common_valid.npy'),valid)
    (ROOT/(scope+'_exclusions.jsonl')).write_text(''.join(json.dumps(dict(r,reason='any_new_detector_view_failure_in_content_group'))+'\n' for r,v in zip(rr,valid) if not v),encoding='utf-8')
    dump(ROOT/(scope+'_coverage.json'),dict(planned=len(rr),valid=int(valid.sum()),new_excluded=int((~valid).sum()),excluded_content_groups=len(bad),historical_excluded=17 if scope=='external' else None,same_valid_all_detectors_and_methods=True))
    assert valid.mean()>=.99,'More than1% new exclusions; investigation required, no completion claim'
    if scope=='development':
        roles=np.array([r['role'] for r in rr]);assert (valid&(roles=='train')).any() and (valid&(roles=='validation')).any()
    else:
        import csv
        coverage=[]
        for gen in sorted({r['generator'] for r in rr}):
            planned=sum(r['generator']==gen for r in rr);n=sum(v and r['generator']==gen for r,v in zip(rr,valid));coverage.append(dict(generator=gen,planned=planned,common_valid=n,new_excluded=planned-n))
        with (ROOT/'external_generator_coverage.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(coverage[0]));writer.writeheader();writer.writerows(coverage)

def freeze():
    catalog=[];files={}
    for det in CFG['detectors']:
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                task=Path('tasks')/det/f'{variant}_seed{seed}';r=json.loads((ROOT/task/'result.json').read_text());assert r['status']=='COMPLETE';selection=r['primary_selection'];s=r['selections'][selection]
                for fn in ['best_'+selection+'.pt','scaler.joblib','result.json','history.csv']:
                    f=task/fn;files[str(f)]=sha(ROOT/f)
                catalog.append(dict(detector=det,variant=variant,seed=seed,selection=selection,epoch=s['epoch'],task=str(task)))
        for f in [(ROOT/'development_features'/det/'contract.json'),(ROOT/'weights'/('fatformer_4class.pth' if det=='fatformer' else 'c2p_clip_20240901.pth'))]:files[str(f.relative_to(ROOT))]=sha(f)
    for f in ['config.json','protocol.md','code_lock.json','data_manifest.jsonl','common_valid.npy']:files[f]=sha(ROOT/f)
    dump(ROOT/'development_freeze.json',dict(status='FROZEN',catalog=catalog,files=files,external_predictions_read=False,external_manifest_metadata_audited=True,primary_variant='tcn12_bce',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    dump(ROOT/'development_completion.json',dict(status='DEVELOPMENT_COMPLETE',tasks=len(catalog),next='automatic external evaluation'))

def main():
    (ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock()
    if not (ROOT/'launch.json').exists():dump(ROOT/'launch.json',dict(pid=os.getpid(),code_lock_sha256=sha(ROOT/'code_lock.json'),started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        for script,stage in [('r08_prepare.py','PREPARE'),('r08_preflight.py','ARCHITECTURE_PREFLIGHT')]:
            state(stage);assert execute(script,[],stage).wait()==0,stage+' failed'
        group('DEVELOPMENT_FEATURES','r08_feature_worker.py','development_features/{det}/completion.json',weights=True)
        common('development')
        group('TRAINING','r08_train.py','training_summary_{det}.json')
        freeze();group('DEVELOPMENT_EVALUATION','r08_evaluate.py','development_evaluation/{det}/summary.json',['development'])
        group('EXTERNAL_FEATURES','r08_extract.py','external_features/{det}/completion.json',['external'])
        common('external');group('EXTERNAL_EVALUATION','r08_evaluate.py','external_evaluation/{det}/summary.json',['external'])
        for script,stage in [('r08_report.py','REPORT'),('r08_review.py','INDEPENDENT_REVIEW')]:
            state(stage);assert execute(script,[],stage).wait()==0,stage+' failed'
        review=json.loads((ROOT/'review.json').read_text());assert review['status']=='PASSED'
        dump(ROOT/'completion.json',dict(status='COMPLETE',tasks=18,review='PASSED',external='AIGCDetectBenchmark already seen',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));state('COMPLETE',tasks=18,review='PASSED')
    except Exception as error:
        dump(ROOT/'failure.json',dict(error=str(error),traceback=traceback.format_exc(),UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));state('FAILED',error=str(error));raise
if __name__=='__main__':main()
