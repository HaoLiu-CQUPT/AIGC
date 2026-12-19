import os,sys,json,hashlib,time,shutil,platform,subprocess,inspect,csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch,torchvision,PIL
from PIL import Image,ImageOps
from torchvision import transforms
ROOT=Path(__file__).resolve().parents[1];E01=ROOT.parent/'E01_dda_author_no_generation_jpeg_20261014';E03=ROOT.parent/'E03_dda_author_fuser_comparison_20261014'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return pd.read_csv(p,dtype={'id':str,'base_id':str})
def main():
    start=time.time();config=json.loads((ROOT/'config.json').read_text());ex=config['extraction']
    assert not (ROOT/'extraction_summary.json').exists(),'do not repeat completed extraction'
    checks={}
    checkpoint=Path('/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth')
    for p,k in [(E01/'shared_raw_logits.csv','cache_sha256'),(E01/'preprocess.json','preprocess_sha256'),(checkpoint,'checkpoint_sha256'),(ROOT/'frozen_E00/group_folds.csv','fold_sha256'),(ROOT/'frozen_E00/mlp_early_stop_groups.csv','early_stop_sha256')]:
        checks[str(p)]=sha(p);assert checks[str(p)]==config[k],str(p)
    assert torchvision.__version__=='0.16.2+cu118' and torch.__version__=='2.1.2+cu118'
    # Snapshot every pre-existing historical artifact, not just referenced input files.
    historical=[]
    for d in [ROOT.parent/'E00_baseline_data_audit_20261014',E01,E03]:
        for p in sorted(d.rglob('*')):
            if p.is_file():historical.append({'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size})
    pd.DataFrame(historical).to_csv(ROOT/'historical_archive_before.csv',index=False)
    dump(ROOT/'server_environment.json',{'host':platform.node(),'python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,'Pillow':PIL.__version__,'gpu_before':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv']).decode(),'disk':shutil.disk_usage(ROOT)._asdict(),'input_hash_checks':checks})
    cache=read(E01/'shared_raw_logits.csv');ids=read(ROOT/'frozen_E00/development_ids.csv')
    assert len(cache)==9028 and not cache.duplicated(['id','branch']).any()
    m=cache[cache.branch.isin(config['branches'])].copy().reset_index(drop=True)
    assert len(m)==6771 and m.id.nunique()==2257 and m.base_id.nunique()==2010
    assert set(m.protocol_version)=={'E00-v1-aligned'} and set(m.detector)=={'dda_author'}
    assert set(m.checkpoint_sha256)=={config['checkpoint_sha256']} and set(m.preprocess_sha256)=={config['preprocess_sha256']}
    for b,a in m.groupby('branch'):
        a=a.set_index('id').loc[ids.id]
        for col in ['base_id','label','group']:assert np.array_equal(a[col].to_numpy(),ids[col].to_numpy())
    controls=read(E01/'controls_manifest.csv');assert len(controls)==363
    for r in controls.itertuples():
        for b,p,h in [('x',r.crop_path,r.crop_sha256),('J80',r.J80crop_path,r.J80crop_sha256)]:
            a=m[(m.id==r.id)&(m.branch==b)].iloc[0];assert a.path==p and a.file_sha256==h
    assert all(Path(p).suffix.lower()=='.png' for p in m[m.branch=='R21'].path)
    shutil.copy2(E01/'preprocess.json',ROOT/'preprocess.json')
    for f in ['controls_manifest.csv','shared_cache_manifest.json','SHARED_CACHE.md']:shutil.copy2(E01/f,ROOT/('E01_'+f))
    # No reusable embedding files were found in the read-only result inventory.
    inventory=[str(p) for p in ROOT.parent.rglob('*') if p.is_file() and ('embedding' in p.name.lower() or p.name.lower().endswith(('features.npy','features.npz'))) and ROOT not in p.parents]
    dump(ROOT/'embedding_cache_search.json',{'paths':inventory,'verified_reusable_cache':False,'decision':'extract fixed DDA head input; logit caches are not embedding caches'})
    assert not inventory,'unreviewed possible embedding cache; inspect before extracting'
    frozen={p.name:sha(p) for p in [ROOT/'config.json',ROOT/'protocol.md',ROOT/'LEARNED_RESPONSE_ARCHITECTURE_V2_20261017.md']}
    dump(ROOT/'protocol_lock.json',{'frozen_before_smoke_UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':frozen})
    torch.set_num_threads(4);torch.manual_seed(20261014);torch.cuda.set_device(ex['device'])
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.hub.set_dir('/srv/aigc/DDA_data/cache/torch/hub');original=torch.hub.load
    def cached(repo,model,*a,**kw):
        if repo=='facebookresearch/dinov2':return original('/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main',model,*a,source='local',**kw)
        return original(repo,model,*a,**kw)
    torch.hub.load=cached
    source=Path('/home/researcher/av_deepfake/DDA/Dual-Data-Alignment/Inference')
    sys.path.insert(0,str(source));from models.dinov2_models_lora import DINOv2ModelWithLoRA
    sources=[];sd=ROOT/'dda_source';sd.mkdir(exist_ok=True)
    for p in list((source/'models').rglob('*.py'))+list(Path('/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main/dinov2').rglob('*.py')):
        sources.append({'path':str(p),'sha256':sha(p)});
        if p.parent==source/'models':shutil.copy2(p,sd/p.name)
    pd.DataFrame(sources).to_csv(ROOT/'model_source_sha256.csv',index=False)
    backbone=Path('/srv/aigc/DDA_data/cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth')
    assert backbone.exists()
    load_start=time.time();model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
    state=torch.load(checkpoint,map_location='cpu');load_result=model.load_state_dict(state['model'],strict=True)
    lorakeys=[k for k in state['model'] if '.lora.' in k];assert len(lorakeys)>0
    assert all(torch.equal(v.cpu(),state['model'][k].cpu()) for k,v in model.state_dict().items())
    state_rows=[{'name':k,'shape':list(v.shape),'sha256':hashlib.sha256(v.contiguous().cpu().numpy().tobytes()).hexdigest(),'lora':'.lora.' in k} for k,v in model.state_dict().items()]
    dump(ROOT/'loaded_model_tensor_hashes.json',state_rows);del state
    for p in model.parameters():p.requires_grad_(False)
    model=model.to(ex['device']).eval();assert sum(p.numel() for p in model.parameters() if p.requires_grad)==0
    contract={'model':'DDA author DINOv2ModelWithLoRA, strict author checkpoint includes original DINOv2 and LoRA and fc','checkpoint_sha256':sha(checkpoint),'backbone_initial_file':str(backbone),'backbone_initial_sha256':sha(backbone),'strict_load':str(load_result),'lora_state_keys':lorakeys,'lora_rank':8,'lora_alpha':1,'all_parameters_frozen':True,'total_DDA_parameters':sum(p.numel() for p in model.parameters()),'layer':'base_model.model.forward_features(x)[x_norm_clstoken] -> base_model.fc input','pooling':'final LayerNorm normalized CLS token; no patch mean or extra pooling','dimension':1024,'return_order':['h','base_model.fc(h)'],'preprocess_sha256':config['preprocess_sha256'],'source_manifest_sha256':sha(ROOT/'model_source_sha256.csv'),'loaded_state_manifest_sha256':sha(ROOT/'loaded_model_tensor_hashes.json'),'load_seconds':time.time()-load_start}
    dump(ROOT/'feature_contract.json',contract)
    modelhash=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    tf=transforms.Compose([transforms.CenterCrop(336),transforms.ToTensor(),transforms.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
    unique={};proof=[];verify_start=time.time()
    # Full preprocessing verification, direct byte equality for every reuse.
    for r in m.itertuples():
        assert sha(r.path)==r.file_sha256
        with Image.open(r.path) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
        ten=tf(rgb);bb=ten.numpy().tobytes();assert hashlib.sha256(bb).hexdigest()==r.tensor_sha256
        if r.tensor_sha256 in unique:
            src=unique[r.tensor_sha256]
            with Image.open(src.path) as im:other=tf(ImageOps.exif_transpose(im).convert('RGB')).numpy().tobytes()
            assert bb==other;proof.append({'id':r.id,'branch':r.branch,'source_id':src.id,'source_branch':src.branch,'tensor_sha256':r.tensor_sha256,'direct_bytes_equal':True})
        else:unique[r.tensor_sha256]=r
    pd.DataFrame(proof,columns=['id','branch','source_id','source_branch','tensor_sha256','direct_bytes_equal']).to_csv(ROOT/'tensor_reuse_proof.csv',index=False)
    assert len(unique)<=ex['forward_budget'];print('INPUT_VERIFIED_UNIQUE',len(unique),flush=True)
    smokeids=set(json.loads((E01/'smoke_ids.json').read_text()));smoke=[r for r in unique.values() if r.id in smokeids];rest=[r for r in unique.values() if r.id not in smokeids]
    feats=[];zvals=[];index={};out=[];inferred=0;headinput=[]
    hook=model.base_model.fc.register_forward_pre_hook(lambda module,args:headinput.append(args[0]))
    torch.cuda.reset_peak_memory_stats()
    def run(entries,phase):
        nonlocal inferred
        for off in range(0,len(entries),ex['batch_size']):
            batch=entries[off:off+ex['batch_size']];tensors=[]
            for r in batch:
                with Image.open(r.path) as im:tensors.append(tf(ImageOps.exif_transpose(im).convert('RGB')))
            xx=torch.stack(tensors).to(ex['device']);headinput.clear()
            with torch.inference_mode():
                h,z=model(xx,return_feature=True);inferred+=len(batch)
                assert h.shape==(len(batch),1024) and z.shape==(len(batch),1)
                assert torch.isfinite(h).all() and torch.isfinite(z).all()
                assert len(headinput)==1 and torch.equal(headinput[0],h)
                expected=model.base_model.fc(h);assert torch.equal(expected,z)
            hs=h.cpu().numpy();zz=z.flatten().cpu().numpy()
            for r,hh,score in zip(batch,hs,zz):
                assert np.isclose(score,r.logit,atol=ex['logit_atol'],rtol=ex['logit_rtol']),('E01 logit mismatch',r.id,r.branch,float(score),r.logit)
                index[r.tensor_sha256]=len(feats);feats.append(hh.copy());zvals.append(float(score))
                out.append({'id':r.id,'branch':r.branch,'tensor_sha256':r.tensor_sha256,'feature_index':len(feats)-1,'logit':float(score),'E01_logit':r.logit,'absolute_logit_difference':abs(float(score)-r.logit),'phase':phase})
            if off%256==0:print('EXTRACT',phase,off,len(entries),flush=True)
    run(smoke,'smoke')
    assert set(r.group for r in smoke)=={'Real','SD2.1','SD3.5','FLUX.1'}
    dump(ROOT/'smoke_check.json',{'passed':True,'unique_single_branch_forwards':inferred,'finite':True,'head_input_exactly_equals_h':True,'fc_h_exactly_equals_returned_z':True,'max_E01_logit_abs_difference':max(r['absolute_logit_difference'] for r in out),'dimension':1024,'no_smoke_performance_computed':True,'outputs_reused_in_full_cache':True})
    print('SMOKE_PASSED_CONTINUE',flush=True);run(rest,'full');hook.remove()
    np.save(ROOT/'features.npy',np.stack(feats));pd.DataFrame(out).to_csv(ROOT/'unique_forward_outputs.csv',index=False)
    m['feature_index']=[index[t] for t in m.tensor_sha256];m['extracted_logit']=[zvals[i] for i in m.feature_index];m['absolute_logit_difference']=abs(m.extracted_logit-m.logit)
    m['feature_contract_sha256']=sha(ROOT/'feature_contract.json');m['model_provenance_sha256']=modelhash;m['feature_array']='features.npy'
    m['feature_array_sha256']=sha(ROOT/'features.npy');m['actual_layer']='final normalized CLS before base_model.fc';m['pooling']='CLS after final norm';m['dimension']=1024
    m.to_csv(ROOT/'feature_manifest.csv',index=False)
    summary={'status':'COMPLETE','rows':len(m),'unique_forward_inputs':inferred,'budget':6771,'saved_by_tensor_equivalence':6771-inferred,'VAE_calls':0,'image_generation_calls':0,'failures':0,'dimension':1024,'max_E01_logit_abs_difference':float(m.absolute_logit_difference.max()),'all_logit_comparisons_passed':True,'seconds':time.time()-start,'verify_seconds':time.time()-verify_start,'gpu_peak_allocated':torch.cuda.max_memory_allocated(),'gpu_peak_reserved':torch.cuda.max_memory_reserved(),'device':ex['device'],'features_sha256':sha(ROOT/'features.npy'),'feature_manifest_sha256':sha(ROOT/'feature_manifest.csv')}
    dump(ROOT/'extraction_summary.json',summary);print('EXTRACTION_COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
