"""Exact historical SD2.1 sampled fp16 contract; per-ID RNG and uint8 truncate."""
from common import *
import io, concurrent.futures, multiprocessing as mp, resource
import numpy as np
from PIL import Image, ImageOps, ImageFile
Image.MAX_IMAGE_PIXELS=None
ImageFile.LOAD_TRUNCATED_IMAGES=False

def build_pair(r):
    key=r['aligned_pixel_sha256'];folder=ROOT/'references'
    x=folder/'x'/key[:2]/(key+'.png');j=folder/'J80'/key[:2]/(key+'.jpg')
    for p in [x,j]:p.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(r['source_path']) as opened:rgb=ImageOps.exif_transpose(opened).convert('RGB');rgb.load()
    left,top=r['crop_left'],r['crop_top']
    crop=rgb.crop((left,top,left+r['aligned_width'],top+r['aligned_height']))
    assert pixel_hash(crop)==key
    # Only one owner is assigned to each exact aligned content key.
    for p,fmt,kwargs in [(x,'PNG',{}),(j,'JPEG',dict(quality=80,subsampling=2,optimize=False,progressive=False))]:
        temp=p.with_name(p.name+'.tmp');crop.save(temp,fmt,**kwargs);temp.replace(p)
    with Image.open(j) as im:jpix=pixel_hash(im.convert('RGB'))
    return {'aligned_pixel_sha256':key,'x_path':str(x),'x_sha256':sha(x),'x_pixel_sha256':key,
            'J80_path':str(j),'J80_sha256':sha(j),'J80_pixel_sha256':jpix}

def build_pair_shard(job):
    index,rows=job;path=ROOT/'reference_pairs'/('%05d.jsonl'%index)
    if path.exists():return len(rows)
    values=[]
    for r in rows:
        try:values.append(build_pair(r))
        except Exception as error:values.append({'aligned_pixel_sha256':r['aligned_pixel_sha256'],'failure':type(error).__name__+': '+str(error)})
    tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(x)+'\n' for x in values));tmp.replace(path)
    return len(rows)

class InputImages:
    def __init__(self, rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index]
        try:
            with Image.open(r['x_path']) as im:arr=np.asarray(im.convert('RGB')).copy()
            return index,arr,None
        except Exception as error:return index,None,type(error).__name__+': '+str(error)

def save_r(row,array,seconds):
    r=dict(row);path=ROOT/'references/R21'/r['id'][4:6]/(r['id']+'.png');path.parent.mkdir(parents=True,exist_ok=True)
    image=Image.fromarray(array,'RGB');tmp=path.with_suffix('.tmp');image.save(tmp,'PNG');tmp.replace(path)
    r.update(R21_path=str(path),R21_sha256=sha(path),R21_pixel_sha256=pixel_hash(image),
             vae_seconds=seconds,reference_ok=True,failure='')
    dump(path.with_suffix('.json'),r)
    return r

def main():
    config=json.loads((ROOT/'config.json').read_text())
    os.environ['CUDA_VISIBLE_DEVICES']=config['device_uuids']['vae']
    import torch
    from diffusers import AutoencoderKL
    from torch.utils.data import DataLoader
    start=time.time();image_lock=json.loads((ROOT/'image_lock.json').read_text());assert image_lock['test_performance_computed']==False
    for name,expected in image_lock['image_code_sha256'].items():assert sha(ROOT/name)==expected
    assert json.loads((ROOT/'model_freeze.json').read_text())['status']=='PASSED'
    device='cuda:0'
    rows=records();valid=[r for r in rows if r['decode_ok'] and r['aligned_width']>0 and r['aligned_height']>0]
    unique={r['aligned_pixel_sha256']:r for r in reversed(valid)}
    (ROOT/'reference_pairs').mkdir(exist_ok=True);(ROOT/'reference_shards').mkdir(exist_ok=True)
    plan=list(unique.values());jobs=[(i//SHARD,plan[i:i+SHARD]) for i in range(0,len(plan),SHARD)]
    with mp.get_context('fork').Pool(8) as pool:
        count=0
        for completed in pool.imap(build_pair_shard,jobs):
            count+=completed;print('X_J_READY',count,len(plan),flush=True)
    pairs={r['aligned_pixel_sha256']:r for p in sorted((ROOT/'reference_pairs').glob('*.jsonl')) for r in map(json.loads,p.open())}
    for r in rows:
        pair=pairs.get(r.get('aligned_pixel_sha256'))
        if pair:r.update(pair)
    dump(ROOT/'pair_summary.json',{'unique_aligned_inputs':len(plan),'JPEG_encodes':sum(not x.get('failure') for x in pairs.values()),
         'PNG_x_encodes':sum(not x.get('failure') for x in pairs.values()),'pair_failures':sum(bool(x.get('failure')) for x in pairs.values()),
         'exact_pixel_deduplication':True})
    for path,expected in [('config.json','d69281aa3f6a0f3c41aaf6778e35464fc6ee8a92e6ac8a8b1eb679f6df6423eb'),
                          ('diffusion_pytorch_model.safetensors','a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815')]:
        assert sha(VAE/path)==expected
    torch.set_num_threads(4);torch.cuda.set_device(device)
    torch.manual_seed(20260922);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    vae=AutoencoderKL.from_pretrained(VAE,torch_dtype=torch.float16,use_safetensors=True,local_files_only=True).to(device).eval()
    for p in vae.parameters():p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats();attempted=0;done=0;failed=0
    for offset in range(0,len(rows),SHARD):
        group=rows[offset:offset+SHARD];target=ROOT/'reference_shards'/('%05d.jsonl'%(offset//SHARD))
        if target.exists():
            old=[json.loads(x) for x in target.open()]
            assert [x['id'] for x in old]==[x['id'] for x in group]
            for x in old:
                if x.get('reference_ok'):assert sha(x['R21_path'])==x['R21_sha256']
            done+=len(old);continue
        results={};work=[]
        for r in group:
            saved=ROOT/'references/R21'/r['id'][4:6]/(r['id']+'.json')
            if saved.exists():
                cached=json.loads(saved.read_text())
                assert cached['file_sha256']==r['file_sha256'] and cached['vae_seed']==r['vae_seed']
                assert sha(cached['R21_path'])==cached['R21_sha256']
                results[r['id']]=cached
            elif r.get('x_path') and not r.get('failure'):work.append(r)
            else:results[r['id']]={**r,'reference_ok':False,'failure':r.get('failure') or 'source_decode_or_geometry_failure'}
        loader=DataLoader(InputImages(work),batch_size=None,num_workers=4,prefetch_factor=2)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            pending=[]
            for index,array,error in loader:
                row=work[index]
                if error:
                    results[row['id']]={**row,'reference_ok':False,'failure':error};failed+=1;continue
                before=time.time()
                try:
                    # Input operation order exactly matches dual_reference_vae.py.
                    xx=array.to(device=device,dtype=torch.float16).permute(2,0,1).unsqueeze(0)/255*2-1
                    generator=torch.Generator(device=device).manual_seed(row['vae_seed'])
                    with (ROOT/'vae_attempts.jsonl').open('a') as f:f.write(json.dumps({'id':row['id'],'seed':row['vae_seed'],'source_sha256':row['file_sha256']})+'\n')
                    attempted+=1
                    with torch.inference_mode():
                        latent=vae.encode(xx).latent_dist.sample(generator=generator)
                        scale=getattr(vae.config,'scaling_factor',.18215);latent=latent*scale
                        yy=vae.decode(latent/scale).sample
                        assert torch.isfinite(yy).all()
                        arr=((yy.float().clamp(-1,1)+1)/2*255).squeeze(0).permute(1,2,0).cpu().numpy().clip(0,255).astype(np.uint8)
                    pending.append(pool.submit(save_r,row,arr,time.time()-before))
                    if len(pending)>=16:
                        value=pending.pop(0).result();results[value['id']]=value
                except Exception as error:
                    results[row['id']]={**row,'reference_ok':False,'failure':type(error).__name__+': '+str(error)}
                    failed+=1;torch.cuda.empty_cache()
            for future in pending:
                value=future.result();results[value['id']]=value
        assert len(results)==len(group)
        ordered=[results[r['id']] for r in group]
        temp=target.with_suffix('.tmp');temp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ordered));temp.replace(target)
        done+=len(group)
        dump(ROOT/'reference_progress.json',{'entries_done':done,'N':len(rows),'VAE_attempts_this_process':attempted,'failures_this_process':failed,'seconds':time.time()-start})
        print('REFERENCE_SHARD_COMPLETE',offset//SHARD,done,len(rows),flush=True)
    output=[json.loads(x) for p in sorted((ROOT/'reference_shards').glob('*.jsonl')) for x in p.open()]
    assert len(output)==len(rows)
    attempts=sum(1 for _ in (ROOT/'vae_attempts.jsonl').open()) if (ROOT/'vae_attempts.jsonl').exists() else 0
    assert attempts<=len(rows), 'VAE attempt budget exceeded; audit before continuation'
    (ROOT/'reference_manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in output))
    dump(ROOT/'reference_summary.json',{'status':'COMPLETE','N':len(rows),'VAE_attempts':attempts,'reference_success':sum(x.get('reference_ok',False) for x in output),
         'failures':sum(not x.get('reference_ok',False) for x in output),'seconds':time.time()-start,
         'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'logical_device':device,
         'physical_gpu':config['devices']['vae'],'physical_gpu_uuid':config['device_uuids']['vae'],
         'vae_config_sha256':sha(VAE/'config.json'),'vae_weight_sha256':sha(VAE/'diffusion_pytorch_model.safetensors'),
         'manifest_sha256':sha(ROOT/'reference_manifest.jsonl'),'Pillow':Image.__version__,'torch':torch.__version__,
         'diffusers':__import__('diffusers').__version__})
    print('REFERENCES_COMPLETE',flush=True)

if __name__=='__main__':main()
