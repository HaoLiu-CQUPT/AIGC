from base38 import *
from external_sources import R29
from selection import AdaptiveConv
import subprocess,torch
def fixed(d):
    configure_torch()
    fr=metadata(R29/'development_freeze.json')
    pilot=R29/'pilot'/d/'result.json'
    models={}
    for row in metadata(verified(R29/'model_catalog.json',fr['catalog_sha256'])):
        if row['detector']!=d:continue
        path=verified(R29/row['task']/'best_bacc.pt',row['files']['best_bacc.pt'])
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['selection_sha256']==row['selection_sha256']==sha(pilot)
        net=AdaptiveConv(CFG['detectors'][d],'fixed')
        net.load_state_dict(saved['model'])
        models[row['seed']]=net.cuda().eval()
    assert set(models)==set(SEEDS)
    scale=frozen.scaler_for(d)
    qs=metadata(pilot)['qualities']
    base=OUT/('chameleon_'+d)
    z=np.load(verified(base.with_suffix('.npz'),metadata(base.with_suffix('.json'))['sha256']))
    r,ids,_,_=r31_inputs.reference('chameleon',d)
    idx=z['index'];h=z['h']
    engine=Forwarder(d,frozen.paths(d,'a01')[2])
    result={s:[] for s in SEEDS}
    for i in range(0,len(idx),48):
        images=list(engine.workers.map(lambda k:r31_inputs.r26.images(r[k])[2],idx[i:i+48]))
        _,vectors=engine.forward((image,q) for image in images for q in qs)
        vals=frozen.score(models,scale,h[i:i+48],vectors.reshape(len(images),8,-1),np.tile(qs,(len(images),1)))
        for s in SEEDS:result[s].append(vals[s])
        print(d,i,flush=True)
    engine.close()
    np.savez(OUT/f'fixed_{d}.npz',index=idx,**{f'R29fixed_{s}':np.concatenate(v) for s,v in result.items()})
    dump(OUT/f'fixed_{d}.json',dict(sha256=sha(OUT/f'fixed_{d}.npz'),qualities=qs,rows=len(idx)))
if __name__=='__main__':
    check('fixed')
    if len(sys.argv)>1:fixed(sys.argv[1])
    else:
        tasks={}
        for d,g in [('univfd',6),('rine4',3)]:
            while not (OUT/f'chameleon_{d}.json').exists():
                assert d not in metadata(OUT/'pilot_status.json')['failed']
                time.sleep(5)
            for _ in range(180):
                run=metadata(UP/'external_status.json')
                own={int(row['gpu']):str(row['pid']) for row in run.get('active',{}).values()}
                args=['nvidia-smi','-i',str(g),'--format=csv,noheader,nounits']
                pids=subprocess.check_output(args+['--query-compute-apps=pid'],text=True).split()
                if (not pids or pids==[own.get(g)]) and int(subprocess.check_output(args+['--query-gpu=memory.free']))>36000:break
                time.sleep(5)
            else:raise RuntimeError('GPU busy')
            tasks[d]=subprocess.Popen([sys.executable,'-u',__file__,d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)))
        assert all(t.wait()==0 for t in tasks.values())
