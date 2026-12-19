from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl
P=Path(__file__).resolve().parents[1]
J5=P.with_name('J05_DDA_gaussian_JPEG_20261216')
J4=P.with_name('J04_probability_response_99Q_20261215')
sys.path.insert(0,str(J5/'scripts'))
from run05 import filtered,CFG,verified,sha,metadata,dump,utc,configure_torch,aligned,torch,np,Image,DA,DETS
from data import paths,upstream
for file,h in metadata(P/'vae_lock.json')['files'].items():verified(P/file,h)
N=11800
B=100
def idle(g):
    cmd=['nvidia-smi','-i',str(g),'--format=csv,noheader,nounits']
    return (not subprocess.check_output(cmd+['--query-compute-apps=pid']).strip()
            and int(subprocess.check_output(cmd+['--query-gpu=memory.free']))>=35000)
def setup():
    j=metadata(verified(J4/'samples.json','64655889722fd04c728ea042eae1ac2cad836f5ec52ec53f81f89d00445b5a2e'))['a01']
    def records(ds):
        path=verified(paths('univfd',ds)[0],upstream()['univfd']['datasets'][ds]['manifest_sha256'])
        with path.open() as f:yield from map(json.loads,f)
    ids={x['id'] for x in j}
    subset={x['id']:x for x in records('a01') if x['id'] in ids}
    rows=[]
    for a in j:
        x=subset[a['id']]
        assert x['aligned_pixel_sha256']==a['analysis_pixel_sha256'] and x['generator']==a['generator'] and x['label']==a['label']
        rows.append(x)
    assert len(rows)==len(ids)==6800
    rows.extend(x for x in records(DA) if x['role']=='validation')
    assert len(rows)==N and len({x['id'] for x in rows})==N
    assert sum(x['label'] for x in rows)==N//2
    dump(P/'rows.json',rows)
    dump(P/'manifest.json',dict(sha256=sha(P/'rows.json'),n=N))
def getrows():
    return metadata(verified(P/'rows.json',metadata(P/'manifest.json')['sha256']))
def claim(folder,order):
    with (folder/'jobs.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        for i in order:
            if (folder/f'{i}.json').exists():continue
            pid=folder/f'{i}.pid'
            if pid.exists() and Path('/proc',pid.read_text()).exists():continue
            pid.write_text(str(os.getpid()))
            return i
def cache(i):
    return P/'cache'/str(i//B)/f'{i}.npy'
class Images:
    def __init__(self,rows):self.rows=rows
    def __getitem__(self,i):
        x=filtered(aligned(self.rows[i]))
        return i,np.asarray(x).copy()
def indices():
    while True:
        k=claim(P/'vae',range(N//B))
        if k is None:return
        yield from range(k*B,(k+1)*B)
def worker():
    configure_torch()
    from diffusers import AutoencoderKL
    base=Path(metadata(Path(CFG['source'])/'config.json')['vae_source'])
    verified(base/'config.json','d69281aa3f6a0f3c41aaf6778e35464fc6ee8a92e6ac8a8b1eb679f6df6423eb')
    verified(base/'diffusion_pytorch_model.safetensors','a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815')
    vae=AutoencoderKL.from_pretrained(base,torch_dtype=torch.float16,local_files_only=True,use_safetensors=True).cuda().eval().requires_grad_(False)
    rows=getrows()
    loader=torch.utils.data.DataLoader(Images(rows),batch_size=None,sampler=indices(),num_workers=3,prefetch_factor=2,multiprocessing_context='fork')
    with torch.inference_mode():
        for i,a in loader:
            if i%B==0:
                start=time.monotonic()
                files={}
                cache(i).parent.mkdir(exist_ok=True,parents=True)
            try:
                x=a.to('cuda:0',dtype=torch.float16).permute(2,0,1)[None]/255*2-1
                latent=vae.encode(x).latent_dist.sample(generator=torch.Generator(device='cuda:0').manual_seed(rows[i]['vae_seed']))
                scale=vae.config.scaling_factor
                y=vae.decode(latent*scale/scale).sample
                assert y.shape==x.shape and torch.isfinite(y).all()
                v=((y.float().clamp(-1,1)+1)/2*255)[0].permute(1,2,0).cpu().numpy().clip(0,255).astype(np.uint8)
                np.save(cache(i),np.stack([a.numpy(),v]))
                files[i]=sha(cache(i))
            except Exception:
                print('Failure',i,rows[i]['id'],flush=True)
                raise
            if (i+1)%B==0:
                dump(P/'vae'/f'{i//B}.json',dict(files=files,utc=utc()))
                print(utc(),i//B,round(time.monotonic()-start,1),flush=True)
def main():
    (P/'vae').mkdir(exist_ok=True)
    if not (P/'manifest.json').exists():setup()
    active={};failed={}
    while True:
        for g,proc in list(active.items()):
            if proc.poll() is not None:
                del active[g]
                if proc.returncode:failed[g]=proc.returncode
        done=len(list((P/'vae').glob('*.json')))
        if not failed and done+len(active)<N//B:
            for g in CFG['gpu_pool']:
                if g in active or not idle(g):continue
                with (P/'logs'/f'vae{g}.log').open('ab') as log:
                    active[g]=subprocess.Popen([sys.executable,'-u',__file__,'worker'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT)
        dump(P/'vae_status.json',dict(done=done*B,utc=utc(),active={g:proc.pid for g,proc in active.items()},failed=failed))
        if not active and (failed or done==N//B):break
        time.sleep(5)
    assert done==N//B and not failed
    dump(P/'vae_done.json',dict(N=N,utc=utc(),failed=failed))
if __name__=='__main__':
    if len(sys.argv)>1:worker()
    else:main()
