from j02_pipeline import *
if __name__=="__main__":
 start=time.time()
 try:
  checklock();step("j02_prepare.py");step("j02_images.py");status("EXTRACT_GENIMAGE")
  with concurrent.futures.ThreadPoolExecutor(3) as pool:
   for f in [pool.submit(lane,d,g) for d,g in CONFIG["gpu_map"].items()]:f.result()
  step("j02_analyze.py");step("j02_verify.py")
  manifest=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(ROOT.rglob("*")) if p.is_file() and p.suffix in [".py",".json",".csv",".md",".joblib"] and p.name not in ["artifact_sha256.csv","status.json","completion.json"]]
  writecsv(ROOT/"artifact_sha256.csv",manifest)
  dump(ROOT/"completion.json",dict(status="COMPLETE",seconds_resumed=time.time()-start,new_A_B_training_calls=0,VAE_calls=0,analysis=json.loads((ROOT/"analysis_complete.json").read_text()),verification=json.loads((ROOT/"result_verification.json").read_text())))
  status("COMPLETE",seconds_resumed=time.time()-start)
 except Exception as e:
  status("FAILED",error=str(e),traceback=traceback.format_exc(),seconds_resumed=time.time()-start);raise
