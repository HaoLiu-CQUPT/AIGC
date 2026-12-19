from j03_common import *
import numpy as np,subprocess
def main():
 checklock();start=time.time();status('WAIT_EXTRACTION');outlogs=ROOT/'logs';outlogs.mkdir(exist_ok=True)
 while not all((ROOT/'logits'/d/'completion.json').exists() for d in CFG['detectors']):
  time.sleep(10)
 rr=rows(ROOT/'data_manifest.jsonl');valid=np.ones(len(rr),bool)
 for d in CFG['detectors']:
  p=ROOT/'logits'/d;meta=json.loads((p/'completion.json').read_text());assert sha(p/'logits.npy')==meta['logits_sha256'];valid&=np.isfinite(np.load(p/'logits.npy')).all(1)&np.isfinite(np.load(p/'full.npy'))
 np.save(ROOT/'common_valid.npy',valid);dump(ROOT/'common_valid_summary.json',dict(N=len(rr),valid=int(valid.sum()),excluded=int((~valid).sum()),failure_ids=[r['id'] for r,v in zip(rr,valid) if not v]))
 assert valid.all(),'Any newly invalid images require recorded common-sample amendment before training'
 status('TRAINING');procs=[]
 for d in CFG['detectors']:
  log=(outlogs/f'train_{d}.log').open('w');p=subprocess.Popen([sys.executable,str(ROOT/'scripts/j03_train.py'),d],stdout=log,stderr=subprocess.STDOUT);procs.append((d,p,log))
 for d,p,log in procs:
  code=p.wait();log.close();assert code==0,(d,code)
 files={}
 for d in CFG['detectors']:
  assert (ROOT/f'training_summary_{d}.json').exists()
  for p in (ROOT/'tasks'/d).rglob('*'):
   if p.is_file() and p.name in ['result.json','best.pt','model.joblib','scaler.joblib']:files[str(p.relative_to(ROOT))]=sha(p)
  files[f'native_calibration_{d}.json']=sha(ROOT/f'native_calibration_{d}.json')
 files['code_lock.json']=sha(ROOT/'code_lock.json');files['sample_lock.json']=sha(ROOT/'sample_lock.json');files['external_cache_lock.json']=sha(ROOT/'external_cache_lock.json')
 dump(ROOT/'development_freeze.json',dict(status='FROZEN',files=files,primary_size=CFG['primary_size'],primary_seed=CFG['primary_seed'],primary_model=CFG['primary_model'],external_predictions_read=False,seconds=time.time()-start))
 for name in ['j03_evaluate.py','j03_report.py']:
  status(name)
  with (outlogs/(name+'.log')).open('w') as log:
   subprocess.run([sys.executable,str(ROOT/'scripts'/name)],stdout=log,stderr=subprocess.STDOUT,check=True)
 status('COMPLETE');dump(ROOT/'completion.json',dict(status='COMPLETE',seconds=time.time()-start,external_selection=False))
if __name__=='__main__':
 try:main()
 except Exception as e:
  import traceback
  dump(ROOT/'pipeline_failure.json',dict(error=type(e).__name__+': '+str(e),traceback=traceback.format_exc()));raise
