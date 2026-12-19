from j02_common import *
import subprocess,concurrent.futures,traceback

def step(script,*args):
    log=ROOT/'logs'/f"{Path(script).stem}{'_'+'_'.join(args) if args else ''}.log";log.parent.mkdir(exist_ok=True)
    with log.open('a') as f:
        result=subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
    if result.returncode:raise RuntimeError(f'{script} {args} exited {result.returncode}; see {log}')

def lane(det,gpu):
    # Do not displace other people's work. GPU id refers to physical GPU.
    while True:
        line=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()
        if int(line)<1500:break
        dump(ROOT/f'waiting_gpu_{det}.json',dict(detector=det,gpu=gpu,memory_used_MiB=int(line),status='WAITING_NO_PREEMPTION'))
        time.sleep(30)
    step('j02_extract.py',det,str(gpu))

def main():
    checklock();start=time.time()
    try:
        step('j02_fit.py');step('j02_prepare.py');step('j02_images.py');status('EXTRACT_GENIMAGE',gpu_map=CONFIG['gpu_map'])
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            for future in [pool.submit(lane,det,gpu) for det,gpu in CONFIG['gpu_map'].items()]:future.result()
        step('j02_analyze.py')
        rr=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.suffix in ['.py','.json','.csv','.md','.joblib'] and p.name not in ['artifact_sha256.csv','status.json','completion.json']]
        writecsv(ROOT/'artifact_sha256.csv',rr)
        dump(ROOT/'completion.json',dict(status='COMPLETE',seconds=time.time()-start,analysis=json.loads((ROOT/'analysis_complete.json').read_text()),new_A_B_training_calls=0,VAE_calls=0,large_images_remain_on_server=True))
        status('COMPLETE',seconds=time.time()-start)
    except Exception as e:
        status('FAILED',error=str(e),traceback=traceback.format_exc(),seconds=time.time()-start);raise

if __name__=='__main__':main()
