import os,sys,time,shutil,subprocess,platform
sys.dont_write_bytecode=True
from r01_common import *
def main():
    assert platform.system()=='Linux' and os.getuid()!=0
    assert not (ROOT/'protocol_lock.json').exists()
    E00=ROOT/'reference_E00';E01=ROOT.parent/'E01_dda_author_no_generation_jpeg_20261014';R00=ROOT.parent/'R00_learned_response_mlp_20261017'
    history=[]
    for d in [ROOT.parent/'E00_baseline_data_audit_20261014',E01,ROOT.parent/'E03_dda_author_fuser_comparison_20261014',R00]:
        for p in sorted(d.rglob('*')):
            if p.is_file():history.append({'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size})
    pd.DataFrame(history).to_csv(ROOT/'historical_archive_before.csv',index=False)
    # An independent stat inventory covers other pre-existing result archives as well.
    rows=[]
    for p in ROOT.parent.rglob('*'):
        if p.is_file() and ROOT not in p.parents:
            st=p.stat();rows.append({'path':str(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
    pd.DataFrame(rows).to_csv(ROOT/'historical_stat_before.csv',index=False)
    weights=read(E00/'weight_hashes.csv');wanted=['/repos/NPR/NPR.pth','/pretrained_weights/fc_weights.pth','/rine/ckpt/model_4class_trainable.pth','/models/ViT-L-14.pt']
    checked=[]
    for r in weights.itertuples():
        if any(s in r.path for s in wanted):
            h=sha(r.path);assert h==r.sha256,r.path;checked.append({'path':r.path,'bytes':Path(r.path).stat().st_size,'sha256':h})
    assert len(checked)==4;pd.DataFrame(checked).to_csv(ROOT/'verified_weight_hashes.csv',index=False)
    for name,k in [('group_folds.csv','fold_sha256'),('mlp_early_stop_groups.csv','early_stop_sha256')]:assert sha(F/name)==CONFIG[k]
    ids=read(F/'development_ids.csv');assert len(ids)==2257 and ids.base_id.nunique()==2010 and not ids.id.duplicated().any()
    cache=read(E01/'shared_raw_logits.csv');assert sha(E01/'shared_raw_logits.csv')==CONFIG['E01_cache_sha256']
    assert len(cache)==9028 and not cache.duplicated(['id','branch']).any()
    for b,sub in cache.groupby('branch'):
        sub=sub.set_index('id').loc[ids.id]
        for k in ['base_id','label','group']:assert np.array_equal(sub[k].to_numpy(),ids[k].to_numpy())
    controls=read(E01/'controls_manifest.csv');assert len(controls)==363
    for r in controls.itertuples():
        for b,p,h in [('x',r.crop_path,r.crop_sha256),('J80',r.J80crop_path,r.J80crop_sha256)]:
            a=cache[(cache.id==r.id)&(cache.branch==b)].iloc[0];assert a.path==p and a.file_sha256==h
    cache[['id','base_id','group','label','branch','path','file_sha256','decoded_pixel_sha256','geometry','source_split']].to_csv(ROOT/'image_manifest.csv',index=False)
    shutil.copy2(E01/'controls_manifest.csv',ROOT/'E01_controls_manifest.csv')
    # Verify the trusted artifact's archived digest before object-dtype ID loading.
    bm=read(R00/'artifact_sha256.csv');r=bm[bm.path=='bootstrap_content_draws.npz'];assert len(r)==1
    bp=R00/'bootstrap_content_draws.npz';assert sha(bp)==r.sha256.iloc[0]
    shutil.copy2(bp,ROOT/bp.name)
    a=np.load(ROOT/bp.name,allow_pickle=True)
    dump(ROOT/'bootstrap_provenance.json',{'source':str(bp),'sha256':sha(bp),'verified_against':str(R00/'artifact_sha256.csv'),'archive_manifest_sha256':sha(R00/'artifact_sha256.csv'),'arrays':{k:{'shape':list(a[k].shape),'dtype':str(a[k].dtype)} for k in a.files},'object_ID_compatibility':'trusted digest verified before allow_pickle; no resampling'})
    # Capture all three model implementations and their vendored CLIP dependency.
    repos=ROOT.parent/'cross_baseline_20260929/repos';src=[]
    for repo in ['NPR','UniversalFakeDetect','rine']:
        for p in sorted((repos/repo).rglob('*.py')):
            rel=p.relative_to(repos);dest=ROOT/'detector_sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);src.append({'path':str(p),'snapshot':str(dest.relative_to(ROOT)),'sha256':sha(p)})
    pd.DataFrame(src).to_csv(ROOT/'model_source_sha256.csv',index=False)
    inventory=[str(p) for p in ROOT.parent.rglob('*') if p.is_file() and ROOT not in p.parents and ('embedding' in p.name.lower() or p.name in ['features.npy','features.npz'])]
    dump(ROOT/'embedding_cache_search.json',{'candidates':inventory,'reusable_for_NPR_UnivFD_RINE':False,'reason':'R00 features belong to DDA; no validated head-input cache for these three complete detectors; all raw and h acquired together once'})
    dump(ROOT/'server_environment.json',{'hostname':platform.node(),'user':os.getenv('USER'),'python':sys.version,'gpu_before':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv']).decode(),'disk':shutil.disk_usage(ROOT)._asdict(),'processes':subprocess.check_output(['ps','-u','researcher','-o','pid,etime,pcpu,pmem,args','--sort=-pcpu']).decode()})
    paths=list(ROOT.glob('*.md'))+[ROOT/'config.json']+list((ROOT/'scripts').glob('r01_*.py'))+list(F.glob('*'))+[ROOT/'model_source_sha256.csv',ROOT/'verified_weight_hashes.csv',ROOT/'bootstrap_content_draws.npz']
    dump(ROOT/'protocol_lock.json',{'frozen_before_any_R01_performance_UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}})
    dump(ROOT/'audit_summary.json',{'status':'PASSED','images':2257,'base_groups':2010,'historical_hashed_files':len(history),'other_historical_stat_files':len(rows),'weights_verified':4,'complete_source_snapshots':len(src),'VAE_calls':0,'E00_reference':'local archived E00 copied into new R01/reference_E00; original remote root incomplete; no old directory written'})
    print('AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
