from j01_common import *
import subprocess,concurrent.futures,traceback
def step(name,*args):
    with (ROOT/(name+'.log')).open('a') as f:
        p=subprocess.run([sys.executable,str(ROOT/'scripts'/name),*args],stdout=f,stderr=subprocess.STDOUT,cwd=str(ROOT))
    if p.returncode:raise RuntimeError(name+' failed, returncode='+str(p.returncode))
def lane(gpu,dets):
    for det in dets:step('j01_extract.py',det,str(gpu))
def main():
    start=time.time();check_lock()
    try:
        step('j01_prepare.py');status('EXTRACTING',gpu_lanes={'3':['dda','univfd'],'4':['npr','rine4']})
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(lane,3,['dda','univfd']),pool.submit(lane,4,['npr','rine4'])]
            for f in futures:f.result()
        step('j01_analyze.py')
        manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name not in ['artifact_sha256.csv','completion.json','pipeline_status.json'] and p.suffix not in ['.npy','.npz','.jpg','.png'] and not p.name.endswith('.log')]
        writecsv(ROOT/'artifact_sha256.csv',manifest)
        dump(ROOT/'completion.json',dict(status='COMPLETE',date_Asia_Shanghai='2026-10-26',seconds=time.time()-start,training_calls=0,VAE_calls=0,test_threshold_tuning=False,report='REPORT.md',large_arrays_and_images='server only'))
        dump(ROOT/'pipeline_status.json',dict(status='COMPLETE',phase='SERVER_RESULTS_READY',seconds=time.time()-start))
    except Exception as e:
        dump(ROOT/'pipeline_status.json',dict(status='FAILED',error=str(e),traceback=traceback.format_exc(),seconds=time.time()-start));raise
if __name__=='__main__':main()
