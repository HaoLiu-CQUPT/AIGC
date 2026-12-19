from pathlib import Path
import sys,os,json,subprocess,time
OUT=Path(__file__).resolve().parents[1]
J=OUT.with_name('J06_Gaussian_VAE_JPEG_20261217')
sys.path.insert(0,str(J/'scripts'))
import vae06 as v
from vae06 import CFG,metadata,sha,verified,utc,dump,N,B,np,torch,Image,DETS,claim,idle,configure_torch,paths,aligned
from scipy.ndimage import gaussian_filter
K=(3,5,9)
for f,h in metadata(OUT/'vae_lock.json')['files'].items():verified(OUT/f,h)
def getrows():
    return metadata(verified(J/'rows.json','679b53070de89826b202f87521359e75fa7d232bef1acf9ad65e22c62737293d'))
def kernel(x,k):
    a=gaussian_filter(np.asarray(x,dtype=np.float32),sigma=(1.,1.,0.),mode='mirror',truncate=float(k//2))
    return Image.fromarray(np.clip(np.rint(a),0,255).astype(np.uint8))
def folder(k):return OUT/f'k{k}'
def worker(k):
    v.P=folder(k)
    v.getrows=getrows
    v.filtered=lambda x:kernel(x,k)
    v.worker()
def main():
    records=getrows()
    with np.load(verified(J/'refs.npz','6e3f7e62f31dcb33e09c1f2a22ca066b13f659e3f936bb97a0d8b3209972bb29')) as a:
        assert np.array_equal(a['id'],[x['id'] for x in records])
        assert np.array_equal(a['vae_seed'],[x['vae_seed'] for x in records])
    verified(J/'paired_scores.npz','a88cd04f25ac23b5661461524258943585ea1b0693b6ac5cfb2e387e99a05c4f')
    for i in (0,3500,6799,6800,11799):
        x=aligned(records[i])
        assert kernel(x,7).tobytes()==v.filtered(x).tobytes()
    start=utc()
    for k in K:
        d=folder(k)/'vae'
        d.mkdir(exist_ok=True,parents=True)
        active={};failed={}
        while True:
            for g,proc in list(active.items()):
                if proc.poll() is not None:
                    del active[g]
                    if proc.returncode:failed[g]=proc.returncode
            done=len(list(d.glob('*.json')))
            if not failed and done+len(active)<N//B:
                for g in CFG['gpu_pool']:
                    if g in active or not idle(g):continue
                    with (OUT/'logs'/f'vae{k}_{g}.log').open('ab') as log:
                        active[g]=subprocess.Popen([sys.executable,'-u',__file__,str(k)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT)
            dump(OUT/'vae_status.json',dict(start=start,k=k,done=done*B,utc=utc(),active={g:proc.pid for g,proc in active.items()},failed=failed))
            if not active and (failed or done==N//B):break
            time.sleep(4)
        assert done==N//B and not failed
        dump(folder(k)/'vae_done.json',dict(n=N,k=k,utc=utc()))
    dump(OUT/'vae_done.json',dict(start=start,utc=utc(),n=N*len(K)))
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:main()
