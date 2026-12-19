import os,sys,shutil,subprocess,time,platform
from r02_common import *
MAP={'S_X':'Learned_X_control','S_J':'Learned_JPEG_only','S_V':'Learned_VAE_only','S_R':'Learned_R_full','Old_Cfull_R':'Old_Cfull_R_tuned','B0_raw':'B0_raw'}
def main():
    assert platform.node()=='YL3' and os.getenv('USER')=='researcher'
    assert not (ROOT/'protocol_lock.json').exists()
    dump(ROOT/'server_environment.json',{'hostname':platform.node(),'user':os.getenv('USER'),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv']).decode(),'memory':subprocess.check_output(['free','-h']).decode(),'disk':shutil.disk_usage(ROOT)._asdict(),'processes':subprocess.check_output(['ps','-eo','user,pid,pcpu,pmem,args','--sort=-pcpu']).decode(),'training':'CPU 8 processes x 1 thread; GPU unused'})
    # Manifest is pinned to the already delivered, repaired R01 archive.
    assert sha(SOURCE/'artifact_sha256.csv')=='f3a071a82a00036185e96652b828944f540572d44e98fb9a57d4a0d0dbfab8fa'
    rows=[]
    for r in read(SOURCE/'artifact_sha256.csv').itertuples():
        p=SOURCE/r.path;assert p.is_file() and sha(p)==r.sha256,str(p);rows.append({'path':str(p),'relative_source':r.path,'bytes':p.stat().st_size,'sha256':r.sha256})
    # Include manifest itself, all legacy archives previously hashed, actual detector dependencies.
    extra=[SOURCE/'artifact_sha256.csv',SOURCE/'artifact_manifest.json']
    extra += [Path(p) for p in read(SOURCE/'historical_archive_before.csv').path]
    extra += [Path(p) for p in read(SOURCE/'verified_weight_hashes.csv').path]
    extra += [Path(p) for p in read(SOURCE/'model_source_sha256.csv').path]
    for p in dict.fromkeys(extra):
        assert p.is_file();rows.append({'path':str(p),'relative_source':'historical dependency','bytes':p.stat().st_size,'sha256':sha(p)})
    dep=pd.DataFrame(rows).drop_duplicates('path');dep.to_csv(ROOT/'readonly_dependencies.csv',index=False)
    F.mkdir(exist_ok=True)
    for p in (SOURCE/'frozen_E00').iterdir():
        if p.is_file():shutil.copy2(p,F/p.name)
    for name in ['bootstrap_content_draws.npz','bootstrap_provenance.json']:
        shutil.copy2(SOURCE/name,ROOT/name)
    assert sha(F/'group_folds.csv')==CONFIG['fold_sha256'];assert sha(F/'mlp_early_stop_groups.csv')==CONFIG['early_stop_sha256']
    ids=read(F/'development_ids.csv');assert len(ids)==2257 and ids.base_id.nunique()==2010
    assert ids.group.value_counts().to_dict()=={'Real':569,'FLUX.1':567,'SD2.1':561,'SD3.5':560}
    for det in DETECTORS:
        a,folds,early,H,outer=data(det);assert H.shape==(2257,4,CONFIG['dimensions'][det]) and np.isfinite(H).all()
        m=read(SOURCE/det/'feature_manifest.csv');assert len(m)==9028 and not m.duplicated(['id','branch']).any()
        for _,z in m.groupby('branch'):
            z=z.set_index('id').loc[ids.id]
            for k in ['base_id','group','label']:assert np.array_equal(z[k],ids[k])
    bp=json.loads((ROOT/'bootstrap_provenance.json').read_text());assert sha(ROOT/'bootstrap_content_draws.npz')==bp['sha256']
    boot=np.load(ROOT/'bootstrap_content_draws.npz',allow_pickle=True);assert np.array_equal(boot['base_ids'],np.unique(ids.base_id)) and boot['group_multiplicities'].shape==(2000,2010)
    # Entire text/source evidence read and retained with exact digests, no historical execution.
    evidence=[]
    for p in sorted(SOURCE.glob('*.md'))+sorted((SOURCE/'scripts').glob('*.py')):
        text=p.read_text();evidence.append({'path':str(p),'sha256':sha(p),'characters_read':len(text)})
    for folder,names in [(SOURCE.parent/'R00_learned_response_mlp_20261017',['REPORT.md','protocol.md','config.json','feature_contract.json','feature_manifest.csv','implementation_amendments.json']), (SOURCE/'reference_E00',['protocol.md','implementation_differences.md','weight_hashes.csv','cache_reuse.csv','evaluation_pool_registry.csv']), (SOURCE.parent/'E01_dda_author_no_generation_jpeg_20261014',['REPORT.md','SHARED_CACHE.md','preprocess.json','controls_manifest.csv','shared_raw_logits.csv'])]:
        for name in names:
            p=folder/name;assert p.is_file(),str(p);raw=p.read_bytes();evidence.append({'path':str(p),'sha256':sha(p),'bytes_read':len(raw)})
    dump(ROOT/'evidence_read.json',evidence)
    oldc=json.loads((SOURCE/'config.json').read_text())
    for k in ['seeds','learning_rate','weight_decay','batch_size','max_epochs','patience','min_delta','fold_sha256','early_stop_sha256','dimensions']:assert oldc[k]==CONFIG[k]
    out=read(SOURCE/'outer_predictions.csv.gz');inner=read(SOURCE/'inner_oof_predictions.csv.gz');mapping=[]
    for det in DETECTORS:
        _,folds,early,H,outer=data(det)
        for alias,orig in MAP.items():
            for seed in (CONFIG['seeds'] if alias.startswith('S_') else [20261014]):
                name=f'{orig}_seed{seed}' if alias.startswith('S_') else orig
                pp=out[(out.detector==det)&(out.method==name)];assert len(pp)==2257 and not pp.id.duplicated().any()
                p=pp.set_index('id').loc[ids.id]
                assert np.array_equal(p.outer_fold,outer)
                for k in ['base_id','group','label']:assert np.array_equal(p[k],ids[k])
                for of in range(5):
                    ip=inner[(inner.detector==det)&(inner.method==name)&(inner.outer_fold==of)];tr=outer!=of
                    assert set(ip.id)==set(ids.id[tr]) and not ip.id.duplicated().any()
                    expect=folds.loc[ip.base_id,'inner_fold_outer_'+str(of)].to_numpy(int);assert np.array_equal(expect,ip.inner_fold)
                    th=threshold(ip.loc[ip.label==0,'score'].to_numpy());assert abs(th-p.loc[p.outer_fold==of,'threshold'].iloc[0])<1e-12
                    if alias.startswith('S_'):
                        task=SOURCE/'tasks'/det/f'{name}_outer{of}';r=json.loads((task/'result.json').read_text());assert r['seed']==seed and r['variant']==orig
                        assert r['outer_fit']['config_sha256']==sha(SOURCE/'config.json') and r['outer_fit']['features_sha256']==sha(SOURCE/det/'features.npy')
                        assert len(list(task.glob('*.pt')))==9
                mapping.append({'detector':det,'alias':alias,'R01_method':name,'seed':seed,'origin':'R01 completed read-only; not trained in R02','outer_source':str(SOURCE/'outer_predictions.csv.gz'),'inner_source':str(SOURCE/'inner_oof_predictions.csv.gz'),'source_manifest_sha256':sha(SOURCE/'artifact_sha256.csv')})
    pd.DataFrame(mapping).to_csv(ROOT/'method_source_mapping.csv',index=False)
    reused=out[out.method.isin([r['R01_method'] for r in mapping])].copy();rev={r['R01_method']:(r['alias']+'_seed'+str(r['seed']) if r['alias'].startswith('S_') else r['alias']) for r in mapping};reused['R01_method']=reused.method;reused['method']=reused.method.map(rev);reused.to_csv(ROOT/'reused_outer_predictions.csv.gz',index=False)
    ii=inner[inner.method.isin(rev)].copy();ii['R01_method']=ii.method;ii['method']=ii.method.map(rev);ii.to_csv(ROOT/'reused_inner_oof_predictions.csv.gz',index=False)
    dump(ROOT/'audit_summary.json',{'status':'PASSED','dependency_files':len(dep),'images':2257,'base_ids':2010,'reused_detector_methods':len(mapping),'VAE_calls':0,'detector_forwards':0,'image_encoding_calls':0})
    paths=list(ROOT.glob('*.md'))+[ROOT/'config.json',ROOT/'readonly_dependencies.csv']+list(F.glob('*'))+list((ROOT/'scripts').glob('r02_*.py'))
    dump(ROOT/'protocol_lock.json',{'before_any_R02_performance':True,'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}})
    print('AUDIT_PASSED',len(dep),flush=True)
if __name__=='__main__':main()
