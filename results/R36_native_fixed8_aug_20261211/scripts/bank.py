from r07_common import CFG,ROOT,metadata,verified,sha,dump,lock
import sys,time,hashlib,json
from pathlib import Path
from shared import DA,dataset_inputs
from native_jpeg import NativeForwarder,mild_view
from crossing import bracket_search,qualities
from data import scaler_for,transform,configure_torch
import numpy as np

r35=Path(CFG['r35'])
r29=Path(CFG['r29'])
sys.path.append(str(r29/'scripts'))
verified(r29/'scripts/evaluate.py',metadata(r29/'code_lock.json')['files']['scripts/evaluate.py'])
from evaluate import Search

plan=metadata(ROOT/'selection_freeze.json')['detectors']
def signature(d,k):
    return hashlib.sha256(json.dumps([d,k,plan[d][k]],sort_keys=True).encode()).hexdigest()

def adaptive(engine,images,options):
    raw,orig=engine.forward((im,0) for im in images)
    search=Search(engine,images,raw)
    for key,pilot in options.items():
        search.probes.fill(0)
        search.forwards.fill(0)
        start=bracket_search(len(images),search.differences,pilot['d'],CFG['search_anchors'])
        q=qualities(np.where(start>0,start,pilot['initial_quality']))
        response=search.selected(q)
        assert np.all(q[start==0]==pilot['qualities']) and np.all(q[start>0,0]==start[start>0])
        yield key,orig,response,dict(native_logit=raw,q=q,start=start.astype('uint8'),probes=search.probes.copy(),jpeg_forwards=search.forwards.copy())

def generate(d,split,lane):
    lock()
    configure_torch()
    opts=plan[d]
    val=split=='val'
    records,valid,_,folder,receipt=dataset_inputs(d,DA)
    assert valid.all()
    all_ids=np.flatnonzero([r['role']==('validation' if val else 'train') for r in records])
    assert len(all_ids)==(5000 if val else 50000)
    ids=np.array_split(all_ids,1 if val else CFG['lanes'][d])[lane]
    out=ROOT/'banks'/d/f'{split}_{lane}'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'completion.json').exists():return
    pilot=opts['d09']
    verified(r35/'pilot'/d/'curves.npz',pilot['curves_sha256'])
    assert receipt['manifest_sha256']==pilot['manifest_sha256']
    for key,opt in opts.items():
        assert opt['qualities']==qualities(opt['initial_quality']).tolist()
        assert opt['manifest_sha256']==pilot['manifest_sha256']
    engine=NativeForwarder(d,folder)
    assert engine.preprocess==pilot['preprocessing']
    scaler=scaler_for(d)
    qset=sorted({q for a in opts.values() for q in a['qualities']},reverse=True)
    cols=[0]+qset
    if not val:
        source=r35/'development_cache'/d/('train_'+split)
        info=metadata(source/'completion.json')
        oldcfg=metadata(r35/'config.json')
        for f in ('native_jpeg','shared','crossing'):
            path='scripts/'+f+'.py'
            verified(ROOT/path,metadata(r35/'code_lock.json')['files'][path])
        assert all(oldcfg[k]==CFG[k] for k in ('augmentation','r16','upstream_module_sha256','detectors','inference_batch'))
        assert info['manifest_sha256']==receipt['manifest_sha256'] and info['preprocessing']==engine.preprocess
        assert info['augmented']==(split=='mild') and not info['adaptive']
        audit=np.load(verified(source/'audit.npy',info['audit_sha256']),mmap_mode='r')
        bank=np.load(verified(source/'features.npy',info['features_sha256']),mmap_mode='r')
        assert np.array_equal(audit['index'],all_ids) and np.all(audit['q']==info['qualities'])
        offsets=np.searchsorted(all_ids,ids)
        oldcols=[0]+info['qualities']
        reuse=[q for q in cols if q in oldcols]
        missing=[q for q in cols if q not in oldcols]
    else:
        reuse,missing=[],[]
    meta=dict(detector=d,split=split,lane=lane,rows=len(ids),columns=cols if not val else list(opts),reused=reuse,
              missing=missing,manifest=receipt['manifest_sha256'],selection=sha(ROOT/'selection_freeze.json'))
    progress=out/'progress.json'
    start,elapsed=0,0.
    if progress.exists():
        last=metadata(progress)
        assert all(last[k]==v for k,v in meta.items())
        start,elapsed=last['done'],last['seconds']
    def mm(name,dtype,shape):
        return np.lib.format.open_memmap(out/(name+'.npy'),mode='r+' if start else 'w+',dtype=dtype,shape=shape)
    vectors=mm('features','float32',(len(ids),len(opts),9,CFG['detectors'][d]) if val else (len(ids),len(cols),CFG['detectors'][d]))
    index=mm('index','int64',(len(ids),))
    assert np.array_equal(index[:start],ids[:start])
    if val:
        trace=mm('audit',[('native_logit','float32'),('q','uint8',(8,)),('start','uint8'),('probes','uint8'),('jpeg_forwards','uint8')],(len(ids),len(opts)))
    tick=time.monotonic()
    engine.process(records[ids[0]],verify_split=True)
    for i in range(start,len(ids),CFG['online_batch']):
        end=min(i+CFG['online_batch'],len(ids))
        batch=engine.load(records,ids[i:end])
        assert all(err is None for _,_,err in batch),batch
        ims=[mild_view(im,records[j]['content_group']) if split=='mild' else im for j,im,_ in batch]
        if val:
            for j,(k,original,response,details) in enumerate(adaptive(engine,ims,opts)):
                assert k==list(opts)[j]
                vectors[i:end,j]=transform(scaler,np.concatenate((original[:,None],response),axis=1))
                for field,v in details.items():trace[field][i:end,j]=v
        else:
            if i==start:
                _,fresh=engine.forward((im,q) for im in ims[:2] for q in reuse)
                expected=bank[offsets[i:i+2]][:,[oldcols.index(q) for q in reuse]]
                np.testing.assert_allclose(transform(scaler,fresh).reshape(expected.shape),expected,rtol=0.002,atol=0.003)
            _,fresh=engine.forward((im,q) for im in ims for q in missing)
            vectors[i:end,[cols.index(q) for q in missing]]=transform(scaler,fresh.reshape(len(ims),len(missing),-1))
            vectors[i:end,[cols.index(q) for q in reuse]]=bank[offsets[i:end]][:,[oldcols.index(q) for q in reuse]]
        index[i:end]=ids[i:end]
        assert np.isfinite(vectors[i:end]).all()
        if (i-start)%(CFG['online_batch']*8)==0 or end==len(ids):
            vectors.flush()
            index.flush()
            if val:trace.flush()
            dump(progress,dict(**meta,done=end,seconds=elapsed+time.monotonic()-tick))
    engine.close()
    assert np.array_equal(index,ids)
    dump(out/'completion.json',dict(**metadata(progress),files={f.name:sha(f) for f in out.glob('*.npy')}))

if __name__=='__main__':
    generate(sys.argv[1],sys.argv[2],int(sys.argv[3]))
