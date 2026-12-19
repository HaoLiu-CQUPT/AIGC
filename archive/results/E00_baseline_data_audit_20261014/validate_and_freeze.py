"""Validate only E00 registration and file consistency. Never train/score models."""
import csv,json,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
O=Path(__file__).resolve().parent;ROOT=O.parents[1]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,value):(O/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def write(name,rows):
    with (O/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    dev=read(O/'development_ids.csv'); folds=read(O/'group_folds.csv');es=read(O/'mlp_early_stop_groups.csv')
    assert len(dev)==2257 and len({r['id'] for r in dev})==2257
    assert all(len(r['base_id'])==12 and len(r['source_sha256'])==64 for r in dev)
    fm={r['base_id']:r for r in folds};assert len(fm)==2010
    assert all(r['outer_fold']==fm[r['base_id']]['outer_fold'] for r in dev)
    assert Counter(r['outer_fold'] for r in folds)=={str(i):402 for i in range(5)}
    splitstats=[]
    for o in range(5):
        train={x for x,r in fm.items() if r['outer_fold']!=str(o)};valid=set(fm)-train
        assert all(fm[x][f'inner_fold_outer_{o}']=='OUTER_VALID' for x in valid)
        for i in range(4):
            inner_valid={x for x in train if fm[x][f'inner_fold_outer_{o}']==str(i)}
            inner_fit=train-inner_valid
            early=[r for r in es if r['outer_fold']==str(o) and r['inner_fold']==str(i)]
            assert {r['base_id'] for r in early}==inner_fit and len(early)==1206
            assert len([r for r in early if r['role']=='early_stop'])==181
            assert not inner_fit&inner_valid and not train&valid
            for scope,gs in [('inner_valid',inner_valid),('inner_fit',inner_fit),('outer_valid',valid)]:
                assert {r['group'] for r in dev if r['base_id'] in gs}=={'Real','SD2.1','SD3.5','FLUX.1'}
            splitstats.append(dict(outer_fold=o,inner_fold=i,outer_validation_groups=402,inner_validation_groups=len(inner_valid),inner_training_groups=len(inner_fit),early_stop_groups=181))
    # DDA sigmoid tables describe the exact same retained images, not another 2257-image set.
    dda=[]
    for ck in ('author','reproduced'):
        d=read(ROOT/f'results/dda_vote_20261010/source/features/pilot_{ck}_group_clean.csv')+read(ROOT/f'results/dda_vote_20261010/source/features/confirm_{ck}_group_clean.csv')
        assert {(r['id'],r['base_image_id'],r['group'],r['label']) for r in d}=={(r['id'],r['base_id'],r['group'],r['label']) for r in dev}
        assert not any(k=='logit' or k.startswith('z_') for k in d[0])
        dda.append(dict(checkpoint=ck,images=len(d),same_development_IDs=True,raw_logit_present=False))
    old=read(O/'source_file_hashes.csv');assert all(sha(Path(r['path']))==r['sha256'] for r in old)
    a=json.loads((O/'remote_audit.json').read_text(encoding='utf-8'))
    sources=a['implementation_sources'];assert all(r['same_as_root_copy'] in ('True','not_applicable') for r in read(O/'implementation_source_hash_comparison.csv'))
    prov=json.loads((ROOT/'results/unseen_generator_20261008/baseline_provenance.json').read_text(encoding='utf-8'))
    wh={r['path']:r['sha256'] for r in a['weight_files']}
    for r in prov['official_repositories'].values():assert wh[r['checkpoint']]==r['checkpoint_sha256']
    assert wh[prov['shared_backbone']['OpenAI CLIP ViT-L/14']]==prov['shared_backbone']['sha256']
    assert wh[prov['fixed_reference_vae']['weights']]==prov['fixed_reference_vae']['weights_sha256']
    assert wh[prov['fixed_reference_vae']['config']]==prov['fixed_reference_vae']['config_sha256']
    summary=json.loads((O/'audit_summary.json').read_text(encoding='utf-8'))
    assert summary['source_cross_base_exact_duplicate_groups']==0 and summary['matrix_dev_base_intersection']==0
    gaps=read(O/'missing_scores.csv')
    assert len({(r['detector'],r['id'],r['branch'],r['q']) for r in gaps})==len(gaps)
    assert all(r['execution']=='NOT_RUN' for r in gaps)
    counts=Counter(r['detector'] for r in gaps)
    assert counts=={'dda_author':27274,'dda_reproduced':27274,'npr':21004,'univfd':20844,'rine4':20844},counts
    for det in counts:
        tasks=[r for r in gaps if r['detector']==det and not r['needed_for'].startswith('E02A')]
        assert len(tasks)==summary['aligned_E01_plus_full_B0_missing'][det]
    pools=read(O/'evaluation_pool_registry.csv');assert all('unverified' in r['status'] for r in pools if r['pool'].startswith('N-') or r['pool'].startswith('CAL-'))
    config={'protocol_version':'E00-v1-aligned','status':'REGISTERED_ONLY_NO_EXPERIMENT_EXECUTION','development_images':2257,'base_groups':2010,'paths_fixed_by':'development_ids.csv and development_branch_hashes.csv','crop_control_images':363,'posterior':'sample','seed':'int(SHA256(id)[:8],16), per-image GPU generator','vae_dtype':'float16','quantization':'clip then uint8 truncate; preserve archived R PNG','jpeg':{'quality':80,'subsampling':2,'optimize':False,'progressive':False,'library':'Pillow; record codec version'},'baselines':{'B0_raw':'full original raw ranking; additionally aligned raw ranking where used','B0_LR':['z_x_aligned'],'BJ':['z_x_aligned','z_J80_aligned-z_x_aligned'],'BJR':['z_x_aligned','z_J80_aligned-z_x_aligned','z_J80R21-z_J80_aligned']},'fixed_LR':{'scaler':'training-only StandardScaler','penalty':'l2','C':1,'class_weight':'balanced','solver':'liblinear','max_iter':5000,'random_state':20261014},'outer_folds':5,'inner_folds':4,'fold_file_sha256':sha(O/'group_folds.csv'),'early_stop_file_sha256':sha(O/'mlp_early_stop_groups.csv'),'model_seeds':[20261014,20261015,20261016],'q_grid':[95,90,80,70,50],'calibration':{'target_FPR':0.05,'comparison':'score > threshold','independent_set_verified':False,'fallback':'training-side grouped OOF Real only; development calibration; no test FPR guarantee','one_percent_tail':'insufficient development Real; report counts and uncertainty'},'new_blind_pool_verified':False,'legacy_manifest':'missing_scores_legacy_full_xJ.csv; alternatives not additive','execution_host_for_future_experiments':'compute.example.invalid','prohibited_in_E00':['training','inference/scoring','image generation','downloading models','remote experiment launch','final evaluation']}
    dump('protocol_config.json',config)
    validation={'status':'PASS','development_IDs_and_hashes':True,'DDA_sigmoid_IDs_match_three_detector_raw_IDs':dda,'outer_inner_earlystop_group_isolation':True,'all_fold_class_and_family_coverage':True,'source_files_unchanged_vs_E00_snapshot':len(old),'remote_local_implementation_match':True,'VAE_and_three_detector_weights_match_prior_provenance':True,'gap_tasks_unique_and_unexecuted':len(gaps),'missing_scores_by_detector':dict(counts),'folds':splitstats,'limits':['no decoded-pixel/semantic near-duplicate independence certification','no new verified evaluation pool','no independent verified calibration set','no model performance computation in E00']}
    dump('validation.json',validation)
    paths=sorted(p for p in O.rglob('*') if p.is_file() and p.name!='artifact_sha256.csv')
    assert not any(p.suffix=='.partial' for p in paths)
    write('artifact_sha256.csv',[dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p)) for p in paths])
    print(json.dumps({'status':'PASS','artifacts':len(paths),'source_files_unchanged':len(old),'gap_tasks':len(gaps),'model_execution':False},ensure_ascii=False))
if __name__=='__main__':main()
