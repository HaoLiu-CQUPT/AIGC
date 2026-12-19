"""Streaming four-branch native h/raw caches, exact tensor reuse and forward ledger."""
from common import *
import io,gzip,resource
import numpy as np
_detector_name=sys.argv[1] if len(sys.argv)>1 else ''
if _detector_name in DETECTORS:
    _runtime_config=json.loads((ROOT/'config.json').read_text())
    os.environ['CUDA_VISIBLE_DEVICES']=_runtime_config['device_uuids'][_detector_name]
import torch
from PIL import Image,ImageOps,ImageFile
from torch.utils.data import DataLoader
from detectors import load_detector
Image.MAX_IMAGE_PIXELS=None;ImageFile.LOAD_TRUNCATED_IMAGES=False
BRANCHES=['x','J80','R21','full']

def preprocess(path,det,tf):
    data=Path(path).read_bytes();file_hash=hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as opened:
        rgb=(ImageOps.exif_transpose(opened) if det=='dda' else opened).convert('RGB');rgb.load()
    pixel=pixel_hash(rgb)
    if det=='npr':w,h=rgb.size;rgb=rgb.crop((0,0,w-w%2,h-h%2))
    tensor=tf(rgb);assert tensor.dtype==torch.float32 and torch.isfinite(tensor).all()
    raw=tensor.numpy().tobytes();raw_hash=hashlib.sha256(raw).hexdigest()
    key=raw_hash+':'+','.join(map(str,tensor.shape))
    return tensor,file_hash,pixel,raw_hash,key

class Images:
    def __init__(self,rows,det,tf):self.rows,self.det,self.tf=rows,det,tf
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index];result=[]
        for branch in BRANCHES:
            path=r.get('source_path' if branch=='full' else branch+'_path')
            expected=r.get('file_sha256' if branch=='full' else branch+'_sha256')
            if not path:result.append({'error':'missing_reference_or_source','branch':branch});continue
            try:
                tensor,file_hash,pixel,raw_hash,key=preprocess(path,self.det,self.tf)
                assert file_hash==expected,'INPUT_HASH_MISMATCH'
                result.append({'tensor':tensor,'file_sha256':file_hash,'pixel_sha256':pixel,'tensor_sha256':raw_hash,
                               'key':key,'path':path,'branch':branch,'shape':list(tensor.shape)})
            except Exception as error:result.append({'error':type(error).__name__+': '+str(error),'branch':branch})
        return r['index'],result

def collate(items):return items

def main():
    det=sys.argv[1];assert det in DETECTORS;start=time.time()
    image_lock=json.loads((ROOT/'image_lock.json').read_text());assert image_lock['test_performance_computed']==False
    for name,expected in image_lock['image_code_sha256'].items():assert sha(ROOT/name)==expected
    config=json.loads((ROOT/'config.json').read_text());device='cuda:0'
    torch.set_num_threads(4);torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=records();n=len(rows);d=DETECTORS[det];out=ROOT/'features'/det;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'summary.json').exists(),'Completed feature cache must not be rerun'
    model,head,tf,checkpoint,historical=load_detector(det,device)
    contract={'detector':det,'dimension':d,'historical_contract':str(historical/'feature_contract.json'),
              'historical_contract_sha256':sha(historical/'feature_contract.json'),'transform':str(tf),
              'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
              'full_loaded_state_matches_historical_exactly':True,'frozen':True,'dtype':'float32','TF32':False,
              'EXIF':'DDA native exif_transpose; three other native entrances convert RGB; aligned references already EXIF-transposed PNG/JPEG',
              'branches':BRANCHES,'head_replay':'exact same forward h through complete original head; historical cached h checked with atol=1e-4,rtol=1e-5',
              'native_full_view':'source image with each original preprocessing; no new common crop/resize',
              'branch_index_definition':'index*4 + branch (x=0,J80=1,R21=2,full=3)',
              'torch':torch.__version__,'Pillow':Image.__version__,
              'historical_feature_manifest':str(historical/'feature_manifest.csv'),'historical_feature_manifest_sha256':sha(historical/'feature_manifest.csv'),
              'historical_feature_array':str(historical/'features.npy'),'historical_feature_array_sha256':sha(historical/'features.npy'),
              'NPR_batching':'at most4 same-shape inputs, frozen eval, native spatial geometry preserved; resource batching fixed before performance'}
    dump(out/'contract.json',contract)
    existing=(out/'features.npy').exists()
    h=np.lib.format.open_memmap(out/'features.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,4,d))
    z=np.lib.format.open_memmap(out/'raw_logits.npy',mode='r+' if existing else 'w+',dtype='float32',shape=(n,4))
    if not existing:h[:]=np.nan;z[:]=np.nan;h.flush();z.flush()
    cached={};done=set();journal=out/'input_manifest.jsonl';native_count=legacy_count=reuse_count=0
    if journal.exists():
        for line in journal.open():
            item=json.loads(line);position=item['position'];done.add(position)
            if 'error' not in item:
                i,b=divmod(position,4)
                assert hashlib.sha256(h[i,b].tobytes()).hexdigest()==item['feature_sha256']
                assert float(z[i,b])==item['raw_logit']
                cached[item['key']]=(position,item['path'])
    legacy={};legacy_array=np.load(historical/'features.npy',mmap_mode='r')
    for r in csvread(historical/'feature_manifest.csv'):
        if det=='npr':
            if not r.get('tensor_shape'):continue
            shape=json.loads(r['tensor_shape'])
        else:shape=[3,336,336] if det=='dda' else [3,224,224]
        key=r['tensor_sha256']+':'+','.join(map(str,shape))
        legacy[key]=r
    capture=[];hook=head.register_forward_pre_hook(lambda module,args:capture.append(args[0]))
    torch.cuda.reset_peak_memory_stats();smoke_done=(out/'smoke_check.json').exists();native_seconds=0.
    def commit(i,b,item,hh,zz,source_kind,source_position=None):
        nonlocal legacy_count,reuse_count
        h[i,b]=hh;z[i,b]=zz
        value={k:v for k,v in item.items() if k not in ['tensor','error']}
        value.update(position=i*4+b,id=rows[i]['id'],branch=BRANCHES[b],feature_index=i*4+b,
                     feature_sha256=hashlib.sha256(np.asarray(hh,dtype=np.float32).tobytes()).hexdigest(),
                     raw_logit=float(zz),source_kind=source_kind,source_position=source_position,
                     tensor_bytes_equal=True if source_kind!='native_forward' else None)
        with journal.open('a') as handle:handle.write(json.dumps(value)+'\n')
        cached[item['key']]=(i*4+b,item['path']);done.add(i*4+b)
        legacy_count+=source_kind=='historical_exact_tensor';reuse_count+=source_kind=='A01_exact_tensor'
    def forward(pending):
        nonlocal native_count,smoke_done,native_seconds
        if not pending:return
        limit=4 if det=='npr' else 16
        if det=='npr':
            shapes={}
            for item in pending:shapes.setdefault(tuple(item[2]['tensor'].shape),[]).append(item)
            batches=[items[off:off+limit] for items in shapes.values() for off in range(0,len(items),limit)]
        else:batches=[pending[off:off+limit] for off in range(0,len(pending),limit)]
        for batch in batches:
            tick=time.perf_counter()
            xx=torch.stack([x[2]['tensor'] for x in batch]).to(device);capture.clear()
            with (out/'forward_ledger.jsonl').open('a') as handle:
                handle.write(json.dumps({'positions':[i*4+b for i,b,item in batch],'single_image_forwards':len(batch)})+'\n')
            native_count+=len(batch)
            try:
                with torch.inference_mode():
                    if det=='dda':hh,zz=model(xx,return_feature=True)
                    else:
                        original=model(xx);zz=original[0] if isinstance(original,tuple) else original
                        assert len(capture)==1;hh=capture[0]
                    assert len(capture)==1 and torch.equal(hh,capture[0])
                    assert hh.shape==(len(batch),d) and zz.shape==(len(batch),1)
                    assert torch.isfinite(hh).all() and torch.isfinite(zz).all()
                    assert torch.equal(head(hh),zz),'Native complete head replay mismatch'
                hh_host=hh.cpu().numpy();zz_host=zz.flatten().cpu().numpy();native_seconds+=time.perf_counter()-tick
                for (i,b,item),value,score in zip(batch,hh_host,zz_host):
                    commit(i,b,item,value,score,'native_forward')
                if not smoke_done:
                    dump(out/'smoke_check.json',{'passed':True,'dimension':d,'finite':True,'complete_native_head_replay_exact':True,
                         'single_image_forwards':len(batch),'no_test_metrics_computed':True,'outputs_kept_in_full_cache':True})
                    smoke_done=True
            except Exception as error:
                if isinstance(error,AssertionError):raise
                for i,b,item in batch:
                    with journal.open('a') as handle:handle.write(json.dumps({'position':i*4+b,'id':rows[i]['id'],'branch':BRANCHES[b],'error':type(error).__name__+': '+str(error)})+'\n')
                    done.add(i*4+b)
                torch.cuda.empty_cache()
    for offset in range(0,n,SHARD):
        marker=out/('shard_%05d.json'%(offset//SHARD))
        if marker.exists():continue
        path=ROOT/'reference_shards'/('%05d.jsonl'%(offset//SHARD))
        while not path.exists():
            pidfile=ROOT/'references.pid'
            if pidfile.exists() and not (Path('/proc')/pidfile.read_text().strip()).exists():raise RuntimeError('Reference process ended before this shard')
            time.sleep(5)
        group=[json.loads(line) for line in path.open()]
        assert [r['index'] for r in group]==list(range(offset,offset+len(group)))
        loader=DataLoader(Images(group,det,tf),batch_size=4,num_workers=4,collate_fn=collate,prefetch_factor=2)
        for batch in loader:
            pending=[];aliases=[];waiting={}
            for i,items in batch:
                for b,item in enumerate(items):
                    if i*4+b in done:continue
                    if 'error' in item:
                        if 'INPUT_HASH_MISMATCH' in item['error']:raise RuntimeError(item['error'])
                        with journal.open('a') as handle:handle.write(json.dumps({'position':i*4+b,'id':rows[i]['id'],**item})+'\n')
                        done.add(i*4+b);continue
                    key=item['key']
                    if key in cached:
                        source,path0=cached[key];other=preprocess(path0,det,tf)[0]
                        assert torch.equal(other,item['tensor'])
                        ii,bb=divmod(source,4);commit(i,b,item,h[ii,bb].copy(),z[ii,bb],'A01_exact_tensor',source)
                    elif key in legacy:
                        r=legacy[key];other=preprocess(r['path'],det,tf)[0];assert torch.equal(other,item['tensor'])
                        value=np.array(legacy_array[int(r['feature_index'])],copy=True)
                        score=float(r.get('extracted_logit') or r['logit'])
                        with torch.inference_mode():expected=head(torch.from_numpy(value).unsqueeze(0).to(device)).item()
                        assert np.isclose(expected,score,atol=1e-4,rtol=1e-5)
                        commit(i,b,item,value,score,'historical_exact_tensor',int(r['feature_index']))
                    elif key in waiting:aliases.append((i,b,item,waiting[key]))
                    else:waiting[key]=(i,b);pending.append((i,b,item))
            forward(pending)
            for i,b,item,(ii,bb) in aliases:
                if np.isfinite(z[ii,bb]):commit(i,b,item,h[ii,bb].copy(),z[ii,bb],'A01_exact_tensor',ii*4+bb)
                else:
                    with journal.open('a') as handle:handle.write(json.dumps({'position':i*4+b,'id':rows[i]['id'],'branch':BRANCHES[b],'error':'equivalent_forward_failed'})+'\n')
                    done.add(i*4+b)
        h.flush();z.flush()
        dump(marker,{'row_start':offset,'row_end':offset+len(group),'entries':len(group),
             'feature_bytes_sha256':hashlib.sha256(h[offset:offset+len(group)].tobytes()).hexdigest(),
             'raw_bytes_sha256':hashlib.sha256(z[offset:offset+len(group)].tobytes()).hexdigest()})
        dump(out/'progress.json',{'rows_completed':offset+len(group),'N':n,'native_forwards_this_process':native_count,
             'historical_reuse_this_process':legacy_count,'within_A01_reuse_this_process':reuse_count,'seconds':time.time()-start})
        print('FEATURE_SHARD_COMPLETE',det,offset//SHARD,offset+len(group),n,flush=True)
    hook.remove();assert len(done)==n*4
    calls=sum(json.loads(line)['single_image_forwards'] for line in (out/'forward_ledger.jsonl').open())
    assert calls<=n*4
    valid=np.isfinite(z).all(1);np.save(out/'main_valid.npy',valid)
    kinds={};input_failures=0
    for line in journal.open():
        item=json.loads(line)
        if 'error' in item:input_failures+=1
        else:kinds[item['source_kind']]=kinds.get(item['source_kind'],0)+1
    dump(out/'summary.json',{'status':'COMPLETE','N':n,'main_valid':int(valid.sum()),'failed_intersection':int((~valid).sum()),
         'dimension':d,'native_forwards':calls,'budget':n*4,'tensor_equivalence_reused':kinds.get('historical_exact_tensor',0)+kinds.get('A01_exact_tensor',0),
         'source_kinds':kinds,'input_failures':input_failures,'native_forward_and_transfer_seconds_this_process':native_seconds,
         'feature_array_sha256':sha(out/'features.npy'),'raw_array_sha256':sha(out/'raw_logits.npy'),
         'manifest_sha256':sha(journal),'contract_sha256':sha(out/'contract.json'),'logical_device':device,
         'physical_gpu':config['devices'][det],'physical_gpu_uuid':config['device_uuids'][det],
         'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),
         'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'seconds':time.time()-start,
         'performance_computed':False})
    print('FEATURES_COMPLETE',det,flush=True)

if __name__=='__main__':main()
