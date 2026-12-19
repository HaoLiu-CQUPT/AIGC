from r04_common import *
import sys,time,subprocess,traceback

def run(name,*args):
    with (ROOT/(name+'.log')).open('w') as log:
        result=subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,args)],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(name+' failed; inspect '+str(ROOT/(name+'.log')))

def main():
    while not (ROOT/'training_summary.json').exists():
        state=json.loads((ROOT/'pipeline_status.json').read_text())
        if state.get('status')=='FAILED':raise RuntimeError('training failed')
        time.sleep(10)
    assert json.loads((ROOT/'training_summary.json').read_text())['status']=='COMPLETE'
    dump(ROOT/'pipeline_status.json',{'phase':'EVALUATING','status':'RUNNING'})
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    available=[]
    for line in query.strip().splitlines():
        index,free,util=map(int,line.split(','))
        if free>=6000 and util<25:available.append(index)
    if not available:raise RuntimeError('No available GPU with >=6GB free and utilization <25%; do not disturb other jobs')
    chosen=available[:4];dump(ROOT/'evaluation_resources.json',{'nvidia_smi_before_external':query,'chosen_GPUs':chosen,'execution':'CPU training; frozen feature inference GPU float32; no backbone forwards'})
    logs=[];jobs=[]
    analysis=None;analyze_log=None
    if not (ROOT/'analysis_summary.json').exists():
        analyze_log=(ROOT/'r04_analyze.py.log').open('w');analysis=subprocess.Popen([sys.executable,str(ROOT/'scripts/r04_analyze.py')],stdout=analyze_log,stderr=subprocess.STDOUT)
    for offset in range(0,len(DETECTORS),len(chosen)):
        for det,gpu in zip(list(DETECTORS)[offset:offset+len(chosen)],chosen):
            log=(ROOT/f'external_{det}.log').open('w');logs.append(log)
            job=subprocess.Popen([sys.executable,str(ROOT/'scripts/r04_external.py'),det,str(gpu)],stdout=log,stderr=subprocess.STDOUT);jobs.append((det,job))
        for det,job in jobs:
            if job.wait()!=0:raise RuntimeError('External '+det+' failed; inspect external_'+det+'.log')
        jobs=[]
    for log in logs:log.close()
    if analysis is not None:
        if analysis.wait()!=0:raise RuntimeError('Development analysis failed')
        analyze_log.close()
    run('r04_external_analyze.py');run('r04_finalize.py')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(ROOT/'pipeline_status.json',{'status':'FAILED','phase':'EVALUATION_OR_REPORT','error':str(e),'traceback':traceback.format_exc()});raise
