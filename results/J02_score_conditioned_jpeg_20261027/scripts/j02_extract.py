from j02_common import *
import numpy as np
from j02_prepare import rgb

def main():
    det,gpu=sys.argv[1:];assert det in DETS
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    import torch
    checklock();start=time.time();out=ROOT/'logits'/det;out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():return
    torch.set_num_threads(2);torch.manual_seed(CONFIG['seed']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(A01/'scripts'))
    from detectors import load_detector
    model,head,tf,checkpoint,historical=load_detector(det,'cuda:0')
    old=json.loads((A01/'features'/det/'contract.json').read_text())
    assert str(tf)==old['transform'] and sha(checkpoint)==old['checkpoint_sha256']
    rr=rows(ROOT/'genimage_manifest.jsonl');imrows=csvread(ROOT/'image_manifest.csv');mp={(r['id'],r['condition'],int(r['q'])):r for r in imrows}
    z=np.full((len(rr),2,6),np.nan,dtype=np.float32);full=np.full((len(rr),2),np.nan,dtype=np.float32);fail=[];calls=0
    capture=[];hook=head.register_forward_pre_hook(lambda m,args:capture.append(args[0]))
    with (out/'forward_ledger.jsonl').open('w') as ledger:
        for i,r in enumerate(rr):
            try:
                tasks=[(c,j,mp[(r['id'],cond,q)]) for c,cond in enumerate(CONFIG['genimage_conditions']) for j,q in enumerate(QS)]
                ts=[]
                for c,j,m in tasks:
                    assert sha(m['path'])==m['sha256'];ts.append(tf(rgb(m['path'])))
                # native complete view of source; common_J90 baseline is its own uncropped condition image.
                assert sha(r['source_path'])==r['file_sha256'];ts.append(tf(rgb(r['source_path'])))
                capture.clear();count=len(ts);calls+=count
                ledger.write(json.dumps(dict(id=r['id'],count=count,time=time.time()))+'\n');ledger.flush()
                with torch.inference_mode():
                    tensor=torch.stack(ts).to('cuda:0')
                    if det=='dda':hh,zz=model(tensor,return_feature=True)
                    else:
                        raw=model(tensor);zz=raw[0] if isinstance(raw,tuple) else raw
                        assert len(capture)==1;hh=capture[0]
                    assert torch.isfinite(zz).all() and torch.equal(head(hh),zz)
                vals=zz.flatten().cpu().numpy();z[i]=vals[:12].reshape(2,6);full[i,0]=vals[12];full[i,1]=z[i,1,0]
            except AssertionError:raise
            except Exception as e:
                fail.append(dict(id=r['id'],error=type(e).__name__+': '+str(e)));torch.cuda.empty_cache()
            if i%100==0:
                np.save(out/'logits.npy',z);np.save(out/'full.npy',full)
                dump(out/'progress.json',dict(detector=det,done=i+1,total=len(rr),seconds=time.time()-start,forwards=calls,failures=len(fail)))
                print('EXTRACT',det,i+1,len(rr),round(time.time()-start,1),flush=True)
    hook.remove();assert calls<=CONFIG['max_new_forwards_per_detector']
    np.save(out/'logits.npy',z);np.save(out/'full.npy',full);writecsv(out/'failures.csv',fail,['id','error'])
    dump(out/'completion.json',dict(status='COMPLETE',detector=det,rows=len(rr),valid=int(np.isfinite(z).all((1,2)).sum()),failed=len(fail),forwards=calls,seconds=time.time()-start,logits_sha256=sha(out/'logits.npy'),full_sha256=sha(out/'full.npy'),checkpoint_sha256=sha(checkpoint),transform=str(tf),frozen=True,TF32=False,head_replay_exact=True,model_freeze_before_GenImage=True))
    print('DETECTOR_COMPLETE',det,flush=True)

if __name__=='__main__':main()
