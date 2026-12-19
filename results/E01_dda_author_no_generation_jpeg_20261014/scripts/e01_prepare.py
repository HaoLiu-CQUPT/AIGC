import sys,time,io,inspect,platform
from collections import defaultdict,Counter
import numpy as np
from scipy.fftpack import dct
import torch,torchvision,PIL
from PIL import Image,features,JpegImagePlugin
from common import *
t0=time.time();torch.set_num_threads(4)
ids=read(FROZEN/'development_ids.csv');assert len(ids)==2257
assert len({r['base_id'] for r in ids})==2010
branches=read(FROZEN/'development_branch_hashes.csv');geometry={r['id']:r for r in read(FROZEN/'image_geometry.csv')}
by={(r['id'],r['branch']):r for r in branches}
for k,n in Counter(r['branch'] for r in branches).items():assert n==2257
verified=[]
for i,r in enumerate(branches):
 h=sha(r['path']);assert h==r['sha256'],('E00 image hash changed',r['path'])
 verified.append({'path':r['path'],'sha256':h,'role':r['branch']})
 if i%1000==0:print('verified_images',i,flush=True)
for r in read(FROZEN/'weight_hashes.csv'):
 if 'DDA_ckpt' in r['path'] or 'vae_sd21' in r['path']:
  h=sha(r['path']);assert h==r['sha256'],('weight hash changed',r['path']);verified.append({'path':r['path'],'sha256':h,'role':'weight/config'})
for r in read(FROZEN/'implementation_source_hash_comparison.csv'):
 if any(s in r['remote_path'] for s in ['dual_reference_','vae_score_resume','matrix_score']):
  h=sha(r['remote_path']);assert h==r['remote_sha256'];verified.append({'path':r['remote_path'],'sha256':h,'role':'E00 implementation'})
extra_dirs=[Path('/home/researcher/av_deepfake/DDA/Dual-Data-Alignment/Inference/models'),Path('/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main')]
for folder in extra_dirs:
 for p in sorted(folder.rglob('*.py')):verified.append({'path':str(p),'sha256':sha(p),'role':'DDA/backbone_source'})
checkpoints=Path('/srv/aigc/DDA_data/cache/torch/hub/checkpoints')
if checkpoints.exists():
 for p in checkpoints.glob('*dinov2*'):verified.append({'path':str(p),'sha256':sha(p),'role':'DINO_pretrained_initialization'})
write(ROOT/'verified_input_artifacts.csv',verified)
pre={'exif':'ImageOps.exif_transpose','color':'RGB','transform':str(transform()),'torch':torch.__version__,'torchvision':torchvision.__version__,'Pillow':PIL.__version__,'jpeg_codec':features.version('jpg'),'libjpeg_turbo':features.check_feature('libjpeg_turbo'),'center_crop_source':inspect.getsource(torchvision.transforms.functional.center_crop)}
dump(ROOT/'preprocess.json',pre);pre_hash=sha(ROOT/'preprocess.json')
params={'protocol':'E00-v1-aligned','detector':'dda_author','checkpoint_sha256':sha('/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth'),'preprocess_sha256':pre_hash,'fold_sha256':sha(FROZEN/'group_folds.csv'),'seed':SEED,'batch_size':16,'device':'cuda:2','dtype':'float32; no autocast; frozen eval','vae_calls':0,'jpeg':{'quality':80,'subsampling':2,'optimize':False,'progressive':False},'duplicate_screen':{'views':['full','aligned'],'phash_hamming_max':8,'dhash_hamming_max':6,'confirmation':'64x64 RGB RMSE <= 12 and grayscale SSIM >= 0.98; ambiguous candidates reviewed before training'},'smoke':'four IDs per source group sorted by SHA256(E01-smoke|ID), plus four changed-geometry Real; checks only finite outputs, coverage, strict checkpoint load and tensor reuse, no smoke AUC','LR':{'C':1,'solver':'liblinear','class_weight':'balanced','max_iter':5000,'scaler':'StandardScaler fit on training only'},'calibration':'4 inner grouped OOF Real within outer training; target 5%; score>threshold','bootstrap':{'replicates':2000,'seed':SEED,'unit':'base_id; paired identical resamples, shared Real'}}
dump(ROOT/'config.json',params)
entries=[];controls=[];pixelrows=[];screen=[];tf=transform()
for i,m in enumerate(ids):
 ident=m['id'];g=geometry[ident];original=rgb(m['source_path']);w,h=original.size
 cw,ch,left,top=[int(g[k]) for k in ['crop_width','crop_height','crop_left','crop_top']]
 assert (w,h)==(int(g['width']),int(g['height']))
 aligned=original.crop((left,top,left+cw,top+ch));changed=(w,h)!=(cw,ch)
 paths={b:by[(ident,b)]['path'] for b in ['x','J80','R21','J80R21']}
 if changed:
  folder=ROOT/'controls';folder.mkdir(exist_ok=True)
  ip=folder/(ident+'_identity.png');cp=folder/(ident+'_crop.png');jp=folder/(ident+'_J80crop.jpg')
  original.save(ip,'PNG');aligned.save(cp,'PNG');aligned.save(jp,'JPEG',**params['jpeg'])
  assert rgb(ip).tobytes()==original.tobytes() and rgb(cp).tobytes()==aligned.tobytes()
  with Image.open(jp) as im:assert JpegImagePlugin.get_sampling(im)==2 and not im.info.get('progressive',False)
  paths['x']=str(cp);paths['J80']=str(jp)
  controls.append({'id':ident,'identity_path':str(ip),'identity_sha256':sha(ip),'crop_path':str(cp),'crop_sha256':sha(cp),'J80crop_path':str(jp),'J80crop_sha256':sha(jp),'left':left,'top':top,'width':cw,'height':ch})
 assert rgb(paths['R21']).size==aligned.size and rgb(paths['J80R21']).size==aligned.size
 full_tensor=tf(original).numpy().tobytes();aligned_tensor=tf(aligned).numpy().tobytes()
 same=full_tensor==aligned_tensor
 for branch in ['x','J80','R21','J80R21','x_full_B0']:
  path=m['source_path'] if branch=='x_full_B0' else paths[branch]
  im=original if branch=='x_full_B0' else (aligned if branch=='x' else rgb(path))
  inp=tf(im).numpy().tobytes()
  entries.append({'id':ident,'base_id':m['base_id'],'group':m['group'],'label':m['label'],'branch':branch,'path':path,'file_sha256':sha(path),'decoded_pixel_sha256':digest(str(im.size).encode()+im.tobytes()),'tensor_sha256':digest(inp),'checkpoint_sha256':params['checkpoint_sha256'],'preprocess_sha256':pre_hash,'source_split':m['source_split'],'geometry':('full-image-B0' if branch=='x_full_B0' else 'aligned'),'full_aligned_tensor_identical':same})
 for view,im in [('full',original),('aligned',aligned)]:
  ph= dct(dct(np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float),axis=0,norm='ortho'),axis=1,norm='ortho')[:8,:8]
  pb=(ph>np.median(ph.flatten()[1:])).flatten(); pb[0]=False
  gray=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS));db=(gray[:,1:]>gray[:,:-1]).flatten()
  thumb=np.asarray(im.resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)
  screen.append((ident,m['base_id'],view,int.from_bytes(np.packbits(pb).tobytes(),'big'),int.from_bytes(np.packbits(db).tobytes(),'big'),thumb))
  pixelrows.append({'id':ident,'base_id':m['base_id'],'view':view,'pixel_sha256':digest(str(im.size).encode()+im.tobytes())})
 if i%200==0:print('prepared',i,flush=True)
write(ROOT/'controls_manifest.csv',controls);write(ROOT/'input_manifest.csv',entries);write(ROOT/'decoded_pixel_hashes.csv',pixelrows)
dups=defaultdict(list)
for r in pixelrows:dups[r['pixel_sha256']].append(r)
exact=[]
for hv,rs in dups.items():
 if len({r['base_id'] for r in rs})>1:
  exact.extend({**r,'relation':'cross_base_exact'} for r in rs)
write(ROOT/'cross_base_exact_duplicates.csv',exact,['id','base_id','view','pixel_sha256','relation'])
# Exhaustive perceptual screening, no labels/logits used; same-base relations already grouped.
candidates=[];confirmed=[]
def ssim(a,b):
 from scipy.ndimage import gaussian_filter
 a=a.mean(2);b=b.mean(2);ma=gaussian_filter(a,1.5);mb=gaussian_filter(b,1.5)
 va=gaussian_filter(a*a,1.5)-ma*ma;vb=gaussian_filter(b*b,1.5)-mb*mb;cov=gaussian_filter(a*b,1.5)-ma*mb
 return float(np.mean(((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))))
for i,a in enumerate(screen):
 for b in screen[i+1:]:
  if a[1]==b[1]:continue
  pd=bin(a[3]^b[3]).count('1');dd=bin(a[4]^b[4]).count('1')
  if pd<=8 or dd<=6:
   rmse=float(np.sqrt(np.mean((a[5]-b[5])**2)));sim=ssim(a[5],b[5]);cf=rmse<=12 and sim>=.98
   row={'id_a':a[0],'base_a':a[1],'view_a':a[2],'id_b':b[0],'base_b':b[1],'view_b':b[2],'phash_distance':pd,'dhash_distance':dd,'rmse_rgb_64':rmse,'ssim_gray_64':sim,'confirmed_by_strict_pixel_similarity':cf}
   candidates.append(row)
   if cf:confirmed.append(row)
fields=['id_a','base_a','view_a','id_b','base_b','view_b','phash_distance','dhash_distance','rmse_rgb_64','ssim_gray_64','confirmed_by_strict_pixel_similarity']
write(ROOT/'near_duplicate_candidates.csv',candidates,fields)
eq=[]
for m in ids:
 x=next(r for r in entries if r['id']==m['id'] and r['branch']=='x');f=next(r for r in entries if r['id']==m['id'] and r['branch']=='x_full_B0')
 eq.append({'id':m['id'],'base_id':m['base_id'],'geometry_changed':m['id'] in {r['id'] for r in controls},'aligned_tensor_sha256':x['tensor_sha256'],'full_tensor_sha256':f['tensor_sha256'],'identical_bytes':x['tensor_sha256']==f['tensor_sha256']})
write(ROOT/'tensor_equivalence.csv',eq)
smoke=set()
for group in ['Real','SD2.1','SD3.5','FLUX.1']:
 ms=sorted([m for m in ids if m['group']==group],key=lambda m:digest(('E01-smoke|'+m['id']).encode()))[:4];smoke.update(m['id'] for m in ms)
smoke.update(r['id'] for r in sorted(controls,key=lambda r:digest(('E01-smoke-crop|'+r['id']).encode()))[:4])
dump(ROOT/'smoke_ids.json',sorted(smoke))
summary={'status':'READY_FOR_DUPLICATE_REVIEW' if not exact and not confirmed else 'CROSS_BASE_RELATIONS_REQUIRE_PROTOCOL_UPGRADE','verified_old_image_files':len(branches),'new_crop_controls':len(controls),'unchanged_aliases':2257-len(controls),'unique_tensor_inputs':len({r['tensor_sha256'] for r in entries}),'nonidentical_full_B0':sum(r['identical_bytes']==False for r in eq),'exact_cross_base_relations':len(exact),'near_candidates_view_pairs':len(candidates),'strict_confirmed_view_pairs':len(confirmed),'elapsed_seconds':time.time()-t0,'vae_calls':0,'Pillow':PIL.__version__}
dump(ROOT/'prepare_summary.json',summary);print(json.dumps(summary),flush=True)
