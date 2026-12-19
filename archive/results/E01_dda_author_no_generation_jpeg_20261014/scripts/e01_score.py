import sys,time,os,subprocess,shutil,platform
import numpy as np
import torch
from common import *
assert load(ROOT/'duplicate_review.json')['training_allowed'] is True
assert sha(ROOT/'near_duplicate_candidates.csv')==load(ROOT/'duplicate_review.json')['candidate_sha256']
config=load(ROOT/'config.json');torch.set_num_threads(4);torch.manual_seed(SEED)
dump(ROOT/'server_execution_environment.json',{'hostname':platform.node(),'python':sys.version,'gpu_snapshot_before_score':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv']).decode(),'disk_usage':shutil.disk_usage(ROOT)._asdict(),'torch_hub':'/srv/aigc/DDA_data/cache/torch/hub'})
torch.cuda.set_device(config['device']);torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
stage_start=time.time();manifest=read(ROOT/'input_manifest.csv')
assert len(manifest)==2257*5
unique={}
for r in manifest:unique.setdefault(r['tensor_sha256'],r)
tf=transform();proof=[]
for r in manifest:
 src=unique[r['tensor_sha256']]
 if src['id']==r['id'] and src['branch']==r['branch']:continue
 a=tf(rgb(r['path'])).numpy().tobytes();b=tf(rgb(src['path'])).numpy().tobytes()
 assert a==b,('tensor bytes differ for a proposed reuse',r['id'],r['branch'])
 proof.append({'id':r['id'],'branch':r['branch'],'reuse_id':src['id'],'reuse_branch':src['branch'],'tensor_sha256':r['tensor_sha256'],'direct_byte_comparison':True,'byte_length':len(a)})
 if len(proof)%500==0:print('VERIFY_REUSE_BYTES',len(proof),flush=True)
write(ROOT/'tensor_reuse_proof.csv',proof)
tensor_proof_seconds=time.time()-stage_start
print('TENSOR_BYTE_PROOF_COMPLETE',len(proof),flush=True)
smoke_ids=set(load(ROOT/'smoke_ids.json'))
smoke=[r for r in unique.values() if r['id'] in smoke_ids]
remaining=[r for r in unique.values() if r['id'] not in smoke_ids]
checkpoint=Path('/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth')
assert sha(checkpoint)==config['checkpoint_sha256']
orig=torch.hub.load
torch.hub.set_dir('/srv/aigc/DDA_data/cache/torch/hub')
def cached(repo,model,*a,**kw):
 if repo=='facebookresearch/dinov2':return orig('/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main',model,*a,source='local',**kw)
 return orig(repo,model,*a,**kw)
torch.hub.load=cached
sys.path.insert(0,'/home/researcher/av_deepfake/DDA/Dual-Data-Alignment/Inference')
from models.dinov2_models_lora import DINOv2ModelWithLoRA
t0=time.time();model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
state=torch.load(checkpoint,map_location='cpu');model.load_state_dict(state['model'],strict=True);del state
model=model.to(config['device']).eval();assert not model.training
for p in model.parameters():p.requires_grad_(False)
model_seconds=time.time()-t0;torch.cuda.reset_peak_memory_stats();scores={};inferred=[]
def run(entries,phase):
 start=time.time()
 for off in range(0,len(entries),config['batch_size']):
  batch=entries[off:off+config['batch_size']];inputs=[]
  for r in batch:
   assert sha(r['path'])==r['file_sha256']
   ten=tf(rgb(r['path']));assert digest(ten.numpy().tobytes())==r['tensor_sha256'];inputs.append(ten)
  images=torch.stack(inputs).to(config['device'])
  with torch.inference_mode():
   raw=model(images).flatten();assert len(raw)==len(batch) and torch.isfinite(raw).all()
   zs=raw.float().cpu().tolist();ps=raw.float().sigmoid().cpu().tolist()
  for r,z,p in zip(batch,zs,ps):
   scores[r['tensor_sha256']]=(z,p,r['id']+'|'+r['branch']);inferred.append({'id':r['id'],'branch':r['branch'],'tensor_sha256':r['tensor_sha256'],'logit':z,'sigmoid':p,'phase':phase})
  if off%256==0:print('SCORE',phase,off,len(entries),flush=True)
 return time.time()-start
smoke_sec=run(smoke,'smoke')
dump(ROOT/'smoke_check.json',{'passed':True,'images':len(smoke_ids),'unique_forward_inputs':len(smoke),'finite':True,'strict_load':True,'preprocessing_tensor_hashes_rechecked':True,'no_performance_selection':True,'reused_in_full_cache':True,'seconds':smoke_sec})
write(ROOT/'smoke_raw_outputs.csv',inferred)
print('SMOKE_PASS_CONTINUE_FULL',flush=True)
full_sec=run(remaining,'full')
write(ROOT/'unique_forward_scores.csv',inferred)
out=[]
for r in manifest:
 z,p,src=scores[r['tensor_sha256']]
 out.append({**r,'logit':z,'sigmoid':p,'reuse_source':src,'forward_reused':src!=r['id']+'|'+r['branch'],'detector':'dda_author','protocol_version':config['protocol']})
write(ROOT/'shared_raw_logits.csv',[r for r in out if r['branch']!='x_full_B0'])
write(ROOT/'full_image_B0_logits.csv',[r for r in out if r['branch']=='x_full_B0'])
assert len(out)==11285 and len(scores)==len(unique)
dump(ROOT/'score_summary.json',{'status':'COMPLETE','shared_rows':9028,'full_B0_rows':2257,'forward_calls_single_image_branch':len(inferred),'budget':9218,'saved_by_tensor_equivalence':11285-len(inferred),'VAE_calls':0,'failures':0,'tensor_proof_seconds':tensor_proof_seconds,'score_stage_seconds':time.time()-stage_start,'model_load_seconds':model_seconds,'smoke_seconds':smoke_sec,'remaining_score_seconds':full_sec,'tf32_matmul':False,'tf32_cudnn':False,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'device':config['device'],'gpu_name':torch.cuda.get_device_name(),'shared_cache_sha256':sha(ROOT/'shared_raw_logits.csv'),'full_B0_sha256':sha(ROOT/'full_image_B0_logits.csv')})
write(ROOT/'failures.csv',[],['stage','id','reason'])
print('SCORE_COMPLETE',json.dumps(load(ROOT/'score_summary.json')),flush=True)
