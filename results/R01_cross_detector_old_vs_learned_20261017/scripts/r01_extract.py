"""One complete native frozen forward supplies both h and z; no image encoding."""
import os,sys,time,inspect,platform,resource,subprocess
sys.dont_write_bytecode=True
import torch,torchvision,PIL
from PIL import Image,ImageFile
from torchvision import transforms
from r01_common import *
ImageFile.LOAD_TRUNCATED_IMAGES=True
REPOS=ROOT.parent/'cross_baseline_20260929/repos'
def load(det,device):
    if det=='npr':
        sys.path.insert(0,str(REPOS/'NPR'));from networks.resnet import resnet50
        model=resnet50(num_classes=1);p=REPOS/'NPR/NPR.pth';state=torch.load(p,map_location='cpu')['model'];state={k.removeprefix('module.'):v for k,v in state.items()}
        result=model.load_state_dict(state,strict=True);assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))]);head=model.fc1;dim=512
        layer='fc1 input';pool='native AdaptiveAvgPool2d(1,1) then flatten after NPR residual, conv1, layer1, layer2'
    elif det=='univfd':
        sys.path.insert(0,str(REPOS/'UniversalFakeDetect'));from models import get_model
        model=get_model('CLIP:ViT-L/14');p=REPOS/'UniversalFakeDetect/pretrained_weights/fc_weights.pth';state=torch.load(p,map_location='cpu');result=model.fc.load_state_dict(state,strict=True)
        assert all(torch.equal(v,state[k]) for k,v in model.fc.state_dict().items())
        tf=transforms.Compose([transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))]);head=model.fc;dim=768
        layer='fc input';pool='native CLIP ViT-L/14 visual CLS -> ln_post -> visual.proj; no new normalization/pooling'
    else:
        sys.path.insert(0,str(REPOS/'UniversalFakeDetect/models'));sys.path.insert(0,str(REPOS/'rine'))
        old=os.getcwd();os.chdir(REPOS/'rine')
        try:
            from src.utils import get_our_trained_model,get_transforms
            model=get_our_trained_model(4,str(device));_,tf,_=get_transforms()
        finally:os.chdir(old)
        p=REPOS/'rine/ckpt/model_4class_trainable.pth';state=torch.load(p,map_location='cpu')
        assert all(torch.equal(model.state_dict()[k].cpu(),v.cpu()) for k,v in state.items());result='official partial trained-state assignment verified key-by-key; full CLIP dependency separately hashed'
        head=model.head;dim=1024;layer='head Sequential input (official returned z, here named h to distinguish detector logit)'
        pool='24 native CLIP visual ln_2 CLS states -> trained proj1 -> softmax(alpha,dim=1) channel-wise layer aggregation -> sum layers -> trained proj2 -> h -> full nonlinear head'
    model=model.float().to(device).eval()
    for p0 in model.parameters():p0.requires_grad_(False)
    assert all(not p0.requires_grad and p0.dtype==torch.float32 for p0 in model.parameters())
    return model,head,tf,dim,layer,pool,str(result),p
def preprocess(path,tf,det):
    with Image.open(path) as im:
        orientation=im.getexif().get(274,1);rgb=im.convert('RGB')
        assert orientation in [None,1],('nontrivial EXIF; do not silently alter official RGB entrance',path,orientation)
    pix=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
    if det=='npr':w,h=rgb.size;rgb=rgb.crop((0,0,w-w%2,h-h%2))
    ten=tf(rgb);assert ten.dtype==torch.float32 and torch.isfinite(ten).all()
    return ten,pix,orientation
def main():
    det=sys.argv[1];assert det in DETECTORS;check_lock();start=time.time();out=ROOT/det;out.mkdir(exist_ok=True)
    assert not (out/'extraction_summary.json').exists()
    # Recheck current occupancy immediately before selecting the frozen nominated device.
    print('GPU_NOW',subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader']).decode(),flush=True)
    device=CONFIG['extraction']['device'];torch.cuda.set_device(device);torch.set_num_threads(4);torch.manual_seed(20261014)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,head,tf,dim,layer,pool,lr,checkpoint=load(det,device);assert dim==CONFIG['dimensions'][det]
    prep={'EXIF':'official existing entrance convert RGB without exif_transpose; all actual orientation tags verified absent/1','color':'RGB','transform':str(tf),'even_dimension_right_bottom_crop':det=='npr','dtype':'float32','autocast':False,'TF32':False,'torch':torch.__version__,'torchvision':torchvision.__version__,'Pillow':PIL.__version__,'RINE_float32_note':'explicit model.float() includes CLIP; historical CUDA CLIP loader may use fp16, so legacy scores not treated as equivalent raw cache'}
    dump(out/'preprocess.json',prep)
    loaded=[{'name':k,'shape':list(v.shape),'dtype':str(v.dtype),'sha256':hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()} for k,v in model.state_dict().items()]
    dump(out/'loaded_model_tensor_hashes.json',loaded)
    contract={'detector':det,'dimension':dim,'layer':layer,'pooling':pool,'classification_head':str(head),'classification_relationship':'native h -> complete original head -> direct Fake-positive detector logit','checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'load_validation':lr,'full_loaded_state_manifest_sha256':sha(out/'loaded_model_tensor_hashes.json'),'source_manifest_sha256':sha(ROOT/'model_source_sha256.csv'),'preprocess_sha256':sha(out/'preprocess.json'),'frozen_parameters':sum(p.numel() for p in model.parameters()),'trainable_detector_parameters':0,'original_forward_unmodified':True,'RINE_aggregation':'single returned 1024-D vector after all trained aggregation/projection modules; entire nonlinear head retained, not a claim of one linear head' if det=='rine4' else None,'new_model_parameters':32*dim+2657,'raw_cache_policy':'fresh raw plus h in same forward; no inverse sigmoid; no legacy full-view or fp16 cache reused'}
    dump(out/'feature_contract.json',contract)
    m=read(ROOT/'image_manifest.csv');unique={};proof=[];rows=[]
    for i,r in enumerate(m.to_dict('records')):
        assert sha(r['path'])==r['file_sha256'];ten,pix,ori=preprocess(r['path'],tf,det);assert pix==r['decoded_pixel_sha256']
        bb=ten.numpy().tobytes();th=hashlib.sha256(bb).hexdigest();r.update(tensor_sha256=th,tensor_shape=json.dumps(list(ten.shape)),orientation=ori)
        if th in unique:
            source=unique[th];other,_,_=preprocess(source['path'],tf,det);assert bb==other.numpy().tobytes()
            proof.append({'id':r['id'],'branch':r['branch'],'source_id':source['id'],'source_branch':source['branch'],'tensor_sha256':th,'direct_bytes_equal':True});r['feature_index']=source['feature_index'];r['reuse_source']=source['id']+'|'+source['branch']
        else:
            r['feature_index']=len(unique);r['reuse_source']=r['id']+'|'+r['branch'];unique[th]=r
        rows.append(r)
        if i%1500==0:print('PREPROCESS',det,i,flush=True)
    assert len(rows)==9028 and len(unique)<=9028
    pd.DataFrame(proof,columns=['id','branch','source_id','source_branch','tensor_sha256','direct_bytes_equal']).to_csv(out/'tensor_reuse_proof.csv',index=False)
    entries=list(unique.values());controls=set(read(ROOT/'E01_controls_manifest.csv').id);smokeids=[]
    for g in ['Real']+FAMILIES:
        opts=[r for r in entries if r['group']==g and r['branch']=='x']
        if g=='Real':
            smokeids += [next(r['id'] for r in opts if r['id'] in controls),next(r['id'] for r in opts if r['id'] not in controls)]
        else:smokeids += [r['id'] for r in opts[:2]]
    smoke=[r for r in entries if r['id'] in smokeids];rest=[r for r in entries if r['id'] not in smokeids]
    # Every forward is accounted before invocation; checkpoints make accidental reruns visible.
    feat=np.lib.format.open_memmap(out/'features.npy',mode='w+',dtype='float32',shape=(len(unique),dim));outputs={};captures=[]
    hook=head.register_forward_pre_hook(lambda mod,args:captures.append(args[0]))
    ledger=out/'forward_ledger.jsonl';assert not ledger.exists(),'existing forward ledger: inspect before any restart; never repeat already computed smoke'
    torch.cuda.reset_peak_memory_stats();batch_size=1 if det=='npr' else CONFIG['extraction']['batch_size_other']
    def run(records,phase):
        for off in range(0,len(records),batch_size):
            batch=records[off:off+batch_size];xx=torch.stack([preprocess(r['path'],tf,det)[0] for r in batch]).to(device);captures.clear()
            with ledger.open('a') as f:f.write(json.dumps({'phase':phase,'feature_indices':[r['feature_index'] for r in batch],'single_image_forwards':len(batch)})+'\n')
            with torch.inference_mode():
                original=model(xx);z=original[0] if isinstance(original,tuple) else original
                assert len(captures)==1;h=captures[0];assert h.shape==(len(batch),dim) and z.shape==(len(batch),1)
                assert torch.isfinite(h).all() and torch.isfinite(z).all();expected=head(h)
                assert torch.equal(expected,z),'head replay differs from original output'
                if det=='rine4':assert torch.equal(h,original[1])
                s=torch.sigmoid(z);hn=h.cpu().numpy();zn=z.flatten().cpu().numpy();sn=s.flatten().cpu().numpy()
            for r,hh,zz,ss in zip(batch,hn,zn,sn):
                idx=r['feature_index'];feat[idx]=hh;outputs[idx]={'logit':float(zz),'sigmoid':float(ss),'feature_sha256':hashlib.sha256(hh.tobytes()).hexdigest(),'phase':phase}
            feat.flush();dump(out/'forward_progress.json',{'single_image_forwards_completed':len(outputs),'budget':9028,'phase':phase})
            if off%512==0:print('FORWARD',det,phase,off,len(records),flush=True)
    run(smoke,'smoke');assert set(r['group'] for r in smoke)=={'Real',*FAMILIES}
    dump(out/'smoke_check.json',{'passed':True,'single_image_forwards':len(outputs),'smoke_ids':smokeids,'crop_and_non_crop':True,'branches':CONFIG['branches'],'dimension':dim,'finite':True,'native_head_h_exact_z':True,'no_smoke_performance_computed':True,'outputs_in_full_cache':True})
    run(rest,'full');hook.remove();assert len(outputs)==len(unique)
    array_hash=sha(out/'features.npy');contract_hash=sha(out/'feature_contract.json');prep_hash=sha(out/'preprocess.json');state_hash=sha(out/'loaded_model_tensor_hashes.json');source_hash=sha(ROOT/'model_source_sha256.csv');weight_hash=sha(checkpoint)
    for r in rows:
        r.update(outputs[r['feature_index']]);r.update(detector=det,dimension=dim,actual_layer=layer,pooling=pool,feature_array='features.npy',feature_array_sha256=array_hash,feature_contract_sha256=contract_hash,preprocess_sha256=prep_hash,model_state_sha256=state_hash,model_source_manifest_sha256=source_hash,checkpoint_sha256=weight_hash,protocol_version='E00-v1-aligned')
    pd.DataFrame(rows).to_csv(out/'feature_manifest.csv',index=False)
    dump(out/'extraction_summary.json',{'status':'COMPLETE','detector':det,'rows':9028,'images':2257,'dimension':dim,'unique_forward_inputs':len(outputs),'forward_budget':9028,'saved_by_tensor_equivalence':9028-len(outputs),'smoke_included':True,'VAE_calls':0,'image_encoding_calls':0,'failures':0,'all_logit_comparisons_passed':True,'comparison':'same original forward versus replay of complete native head on h; exact','features_sha256':sha(out/'features.npy'),'feature_manifest_sha256':sha(out/'feature_manifest.csv'),'wall_seconds':time.time()-start,'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'device':device})
    print('EXTRACTION_COMPLETE',det,time.time()-start,flush=True)
if __name__=='__main__':main()
