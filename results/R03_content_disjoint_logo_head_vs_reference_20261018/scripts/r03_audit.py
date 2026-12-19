import os,sys,shutil,subprocess,time,platform,itertools
from concurrent.futures import ThreadPoolExecutor
from r03_common import *
PINS={'R01_cross_detector_old_vs_learned_20261017':'f3a071a82a00036185e96652b828944f540572d44e98fb9a57d4a0d0dbfab8fa','R02_same_feature_architecture_20261018':'e86328dad5edbc173e39d4c280bb4e0b01c64e4ee6d10943ab025cf02084d12b'}
def main():
    assert platform.node()=='YL3' and os.getenv('USER')=='researcher';assert not (ROOT/'protocol_lock.json').exists()
    dump(ROOT/'server_environment.json',{'hostname':platform.node(),'user':os.getenv('USER'),'python':sys.version,'gpu':subprocess.check_output(['nvidia-smi']).decode(),'memory':subprocess.check_output(['free','-h']).decode(),'disk':shutil.disk_usage(ROOT)._asdict(),'CPU_count':os.cpu_count(),'processes':subprocess.check_output(['ps','-eo','user,pid,pcpu,pmem,etime,args','--sort=-pcpu']).decode(),'selected_resources':'24 CPU workers each one thread; GPU unused'})
    expected={}
    for folder in [SOURCE,R02]:
        assert sha(folder/'artifact_sha256.csv')==PINS[folder.name]
        for r in read(folder/'artifact_sha256.csv').itertuples():expected[str(folder/r.path)]=r.sha256
        expected[str(folder/'artifact_sha256.csv')]=PINS[folder.name]
        for name in ['artifact_manifest.json','SYNC_VERIFICATION.json']:expected[str(folder/name)]=sha(folder/name)
    for r in read(R02/'readonly_dependencies.csv').itertuples():
        if r.path in expected:assert expected[r.path]==r.sha256
        expected[r.path]=r.sha256
    for name in ['verified_weight_hashes.csv','model_source_sha256.csv']:
        for r in read(SOURCE/name).itertuples():expected[r.path]=r.sha256
    # Actual source image bytes: validate all archived branches read-only; never decode or encode.
    for r in read(SOURCE/'image_manifest.csv').itertuples():
        if r.path in expected:assert expected[r.path]==r.file_sha256
        expected[r.path]=r.file_sha256
    for r in read(SOURCE/'reference_E00/weight_hashes.csv').itertuples():
        if Path(r.path).is_file():expected[r.path]=r.sha256
    def verify(kv):
        p,h=kv;assert Path(p).is_file() and sha(p)==h,p
        return {'path':p,'bytes':Path(p).stat().st_size,'sha256':h,'access':'read-only'}
    with ThreadPoolExecutor(max_workers=8) as pool:dep=list(pool.map(verify,expected.items()))
    pd.DataFrame(dep).to_csv(ROOT/'readonly_dependencies.csv',index=False)
    print('HISTORICAL_HASHES_VERIFIED',len(dep),flush=True)
    evidence=[]
    for folder,names in [(SOURCE,['REPORT.md','protocol.md','config.json','implementation_amendments.json','delivery_manifest_repair.json','training_code_lock.json','bootstrap_provenance.json']), (R02,['REPORT.md','protocol.md','config.json','protocol_lock.json','method_source_mapping.csv','readonly_dependencies.csv','artifact_sha256.csv','SYNC_VERIFICATION.json']), (SOURCE/'reference_E00',['protocol.md','implementation_differences.md','weight_hashes.csv','cache_reuse.csv','evaluation_pool_registry.csv']), (SOURCE.parent/'R00_learned_response_mlp_20261017',['REPORT.md','protocol.md','config.json','feature_contract.json','feature_manifest.csv','implementation_amendments.json']), (SOURCE.parent/'E01_dda_author_no_generation_jpeg_20261014',['REPORT.md','SHARED_CACHE.md','preprocess.json','controls_manifest.csv','shared_raw_logits.csv'])]:
        for p in [folder/name for name in names]+(sorted((folder/'scripts').glob('*.py')) if folder in [SOURCE,R02] else []):
            raw=p.read_bytes();dest=ROOT/'evidence'/p.relative_to(ROOT.parent);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);evidence.append({'source':str(p),'sha256':sha(p),'bytes_fully_read':len(raw),'snapshot':str(dest.relative_to(ROOT))})
    dump(ROOT/'evidence_read.json',evidence)
    dump(ROOT/'E00_source_registration.json',{'original_remote_directory_exists':(ROOT.parent/'E00_baseline_data_audit_20261014').exists(),'trusted_snapshot':str(SOURCE/'reference_E00'),'verification':'all snapshot members verified against pinned repaired R01 manifest','evaluation_pool_registry_sha256':sha(SOURCE/'reference_E00/evaluation_pool_registry.csv'),'historical_write':False})
    F.mkdir(exist_ok=True)
    for p in (SOURCE/'frozen_E00').iterdir():
        if p.is_file():shutil.copy2(p,F/p.name)
    for name in ['bootstrap_content_draws.npz','bootstrap_provenance.json']:shutil.copy2(SOURCE/name,ROOT/name)
    assert sha(F/'group_folds.csv')==CONFIG['fold_sha256'];assert sha(F/'mlp_early_stop_groups.csv')==CONFIG['early_stop_sha256']
    ids=read(F/'development_ids.csv');assert len(ids)==2257 and ids.base_id.nunique()==2010 and not ids.id.duplicated().any()
    assert ids.group.value_counts().to_dict()=={'Real':569,'FLUX.1':567,'SD2.1':561,'SD3.5':560}
    controls=read(SOURCE/'E01_controls_manifest.csv');assert len(controls)==363
    contracts=[]
    for det in DETECTORS:
        folder=SOURCE/det;contract=json.loads((folder/'feature_contract.json').read_text());ex=json.loads((folder/'extraction_summary.json').read_text())
        assert contract['dimension']==CONFIG['dimensions'][det] and contract['trainable_detector_parameters']==0
        assert sha(folder/'loaded_model_tensor_hashes.json')==contract['full_loaded_state_manifest_sha256']
        assert sha(folder/'preprocess.json')==contract['preprocess_sha256']
        assert ex['status']=='COMPLETE' and ex['all_logit_comparisons_passed']
        assert sha(folder/'features.npy')==ex['features_sha256'] and sha(folder/'feature_manifest.csv')==ex['feature_manifest_sha256']
        m=read(folder/'feature_manifest.csv');h=np.load(folder/'features.npy',mmap_mode='r');assert len(m)==9028 and h.shape==(9028,CONFIG['dimensions'][det]) and np.isfinite(h).all()
        assert not m.duplicated(['id','branch']).any()
        for branch,z in m.groupby('branch'):
            z=z.set_index('id').loc[ids.id]
            for k in ['base_id','group','label']:assert np.array_equal(z[k],ids[k])
        for r in m.itertuples():
            assert hashlib.sha256(h[r.feature_index].tobytes()).hexdigest()==r.feature_sha256
            assert r.dimension==CONFIG['dimensions'][det] and r.feature_array_sha256==ex['features_sha256']
            assert r.feature_contract_sha256==sha(folder/'feature_contract.json') and r.preprocess_sha256==contract['preprocess_sha256'] and r.model_state_sha256==contract['full_loaded_state_manifest_sha256']
            assert len(r.tensor_sha256)==64 and len(r.decoded_pixel_sha256)==64
        for name in ['feature_contract.json','preprocess.json','loaded_model_tensor_hashes.json','extraction_summary.json']:
            dest=ROOT/'cache_contracts'/det/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/name,dest)
        contracts.append({'detector':det,'dimension':contract['dimension'],'features':str(folder/'features.npy'),'sha256':ex['features_sha256'],'keys':len(m),'native_interface':contract['layer'],'historical_native_head_replay_verified':True,'new_forwards':0})
    dump(ROOT/'cache_validation.json',contracts)
    bp=json.loads((ROOT/'bootstrap_provenance.json').read_text());assert sha(ROOT/'bootstrap_content_draws.npz')==bp['sha256']
    assert sha(bp['verified_against'])==bp['archive_manifest_sha256']
    bm=read(bp['verified_against']);assert bm.loc[bm.path=='bootstrap_content_draws.npz','sha256'].item()==bp['sha256']
    boot=np.load(ROOT/'bootstrap_content_draws.npz',allow_pickle=True);assert np.array_equal(boot['base_ids'],np.unique(ids.base_id)) and boot['group_multiplicities'].shape==(2000,2010)
    # Save complete, detector-independent split memberships and intersections before any fitting.
    ids,folds,early,H,outer=data('npr');summ=[];intersections=[]
    for target in FAMILIES:
        testids=[]
        for of in range(5):
            train,test,inn,parts=split(ids,folds,early,outer,target,of);testids.extend(ids.id[test]);folder=ROOT/'isolation'/target/f'outer{of}';folder.mkdir(parents=True)
            for role,mask in [('outer_train',train),('outer_test',test)]:
                ids.loc[mask].to_csv(folder/(role+'.csv'),index=False)
                summ.append({'target':target,'outer_fold':of,'inner_fold':-1,'role':role,'images':int(mask.sum()),'bases':ids.base_id[mask].nunique(),'groups':json.dumps(ids.group[mask].value_counts().to_dict())})
            for inf,(ft,es,tr,va) in enumerate(parts):
                masks={'fit':ft,'early_stop':es,'inner_train':tr,'inner_val':va,'outer_test':test}
                for role,mask in masks.items():
                    ids.loc[mask].to_csv(folder/f'inner{inf}_{role}.csv',index=False);summ.append({'target':target,'outer_fold':of,'inner_fold':inf,'role':role,'images':int(mask.sum()),'bases':ids.base_id[mask].nunique(),'groups':json.dumps(ids.group[mask].value_counts().to_dict())})
                for a,b in itertools.combinations(['fit','early_stop','inner_val','outer_test'],2):
                    overlap=set(ids.base_id[masks[a]])&set(ids.base_id[masks[b]]);assert not overlap
                    intersections.append({'target':target,'outer_fold':of,'inner_fold':inf,'role_a':a,'role_b':b,'base_intersection':len(overlap)})
        assert len(testids)=={'SD2.1':1130,'SD3.5':1129,'FLUX.1':1136}[target] and len(set(testids))==len(testids) and set(testids)==set(ids.id[ids.group.isin(['Real',target])])
    pd.DataFrame(summ).to_csv(ROOT/'isolation_counts.csv',index=False);pd.DataFrame(intersections).to_csv(ROOT/'isolation_assertions.csv',index=False)
    dump(ROOT/'audit_summary.json',{'status':'PASSED','dependency_files':len(dep),'images':2257,'base_ids':2010,'formal_MLP_fits':7290,'formal_LR_fits':1890,'smoke_tasks':6,'smoke_max_optimizer_steps':12,'old_models_reused':0,'VAE_calls':0,'image_encoding_calls':0,'detector_forwards':0})
    locked=list(ROOT.glob('*.md'))+[ROOT/'config.json',ROOT/'readonly_dependencies.csv',ROOT/'bootstrap_content_draws.npz']+list(F.glob('*'))+list((ROOT/'scripts').glob('*.py'))+list((ROOT/'isolation').rglob('*.csv'))+[ROOT/'isolation_counts.csv',ROOT/'isolation_assertions.csv',ROOT/'cache_validation.json']
    dump(ROOT/'protocol_lock.json',{'before_any_smoke_or_R03_performance':True,'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':{str(p.relative_to(ROOT)):sha(p) for p in locked}})
    print('AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
