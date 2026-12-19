"""Freeze external scope/components, budgets, shared draws and all code before scores."""
from common import *
import shutil,subprocess
import numpy as np

def image_freeze():
    data=records();audit=json.loads((ROOT/'audit_summary.json').read_text());models=json.loads((ROOT/'model_freeze.json').read_text())
    assert audit['status']=='COMPLETE' and models['status']=='PASSED'
    assert len(data)==152598 and len({r['generator'] for r in data})==17
    n=len(data);valid=[r for r in data if r['decode_ok']]
    total_pixels=sum(r['aligned_width']*r['aligned_height'] for r in valid)
    unique={r['aligned_pixel_sha256']:r for r in valid}
    unique_pixels=sum(r['aligned_width']*r['aligned_height'] for r in unique.values())
    gpu_rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits']).decode().splitlines()))
    available=sorted([r for r in gpu_rows if float(r[2])>=24000],key=lambda r:(float(r[3]),-float(r[2]),int(r[0])))
    assert len(available)>=5,'Wait for GPU memory headroom; do not stop other jobs'
    devices={name:'cuda:'+r[0].strip() for name,r in zip(['vae','dda','npr','univfd','rine4'],available[:5])}
    config={'experiment':'A01','continuation_of':str(PRIOR),'date_Asia_Shanghai':'2026-10-20','host':'compute.example.invalid',
       'detectors':DETECTORS,'methods':['B0_raw_aligned','Hx_LR','S_X','S_J','S_V','S_R','D_R','B0_raw_full'],
       'seeds':[20261014,20261015,20261016],'outer_folds':5,'learning_outer_models':320,
       'devices':devices,'device_uuids':{name:r[1].strip() for name,r in zip(devices,available[:5])},
       'resource_selection':'five least-busy GPUs with >=24000 MiB free at image lock; no experiment performance used',
       'native_forward_batch_sizes':{'dda':16,'npr':4,'univfd':16,'rine4':16},'NPR_batches':'grouped by native spatial shape','vae_batch_size':1,
       'native_dtype':'float32, frozen eval, TF32 false','response_dtype':'float32; CPU one thread; historical own scalers',
       'image_contract':{'EXIF':'exif_transpose before aligned image construction','color':'RGB','alignment':'center crop to multiples of eight with floor offsets',
           'JPEG80':{'subsampling':2,'optimize':False,'progressive':False},'VAE':'frozen historical SD2.1',
           'posterior':'sample','seed':'int(SHA256(stable_id)[:8],16)','dtype':'float16',
           'normalization_operation_order':'(x.to(float16)/255)*2-1','latent_scaling':'multiply then divide original scaling factor',
           'quantization':'((decoded.float().clamp(-1,1)+1)/2*255).numpy().clip(0,255).astype(uint8); truncate',
           'R21':'PNG, no post JPEG; no tiling, mode, padding or rounding changes'},
       'stable_id':'A01_ + SHA256(UTF8 complete ZIP relative path)','N':n,'generators':sorted({r['generator'] for r in data}),
       'budget':{'source_decode_files':n,'VAE_single_image_calls_max':n,'JPEG_encodes_max':n,
                 'aligned_native_single_image_forwards_max':12*n,'full_native_single_image_forwards_max':4*n,
                 'all_forward_smoke_included':True,'legacy_and_within_TEST_exact_tensor_reuse':True,
                 'unique_aligned_source_pixels':len(unique),'aligned_RGB_raster_bytes':3*total_pixels,
                 'unique_aligned_RGB_raster_bytes':3*unique_pixels,'feature_float32_array_bytes':n*4*4*sum(DETECTORS.values()),
                 'space_note':'Source ZIP/chunks retained; decoded source 36.55 GB. PNG storage depends on compression; reserve raw RGB sizes plus JPEG, feature/statistic and 40 GB margin.'},
       'bootstrap':{'replicates':2000,'seed':20261019,'unit':'external content component','shared_all_models_detectors':True,'RNG':'NumPy default_rng PCG64 multinomial(G,1/G), batches of 32'},
       'main_effective_set':'Within each detector require finite x/J80/R21/full logits and native h; all methods use the same intersection. Native baselines additionally report all available legal images.',
       'aggregation':'mean own five outer model metrics within seed, then mean all three seeds; LR deterministic five only; B0 one ranking with five threshold views; no prediction ensemble',
       'thresholds':'each archived outer own training inner-OOF Real threshold; strict score>threshold; B0 full threshold0 explicitly original default',
       'test_training':False,'test_scaler_fit':False,'test_parameter_selection':False,'test_threshold_tuning':False,
       'reload':{'DEV_scores':'bitwise equal to historical binary records','external_scores':'bitwise equal with identical original shard batch shapes','threshold_atol':1e-12,'threshold_rtol':0},
       'near_duplicate_screen':audit['screen'],'semantic_independence_proven':False,'follow_on_experiments':False}
    dump(ROOT/'config.json',config)
    provenance=json.loads((DOWNLOAD/'source_identity.json').read_text());provenance['archive_sha256_verified']=True
    provenance['verified_record_sha256']=sha(ROOT/'archive_verified.json');dump(ROOT/'source_identity.json',provenance)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv']).decode()
    dump(ROOT/'image_lock.json',{'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'test_performance_computed':False,
         'data_manifest_sha256':sha(ROOT/'data_manifest.jsonl'),'model_catalog_sha256':sha(ROOT/'model_catalog.csv'),
         'config_sha256':sha(ROOT/'config.json'),'image_code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/common.py',ROOT/'scripts/audit.py',ROOT/'scripts/references.py',ROOT/'scripts/detectors.py',ROOT/'scripts/features.py']},
         'disk':shutil.disk_usage(ROOT)._asdict(),'gpu_at_lock':gpu})
    chosen=[]
    for gen in config['generators']:
        for label in [0,1]:
            candidates=[r['id'] for r in valid if r['generator']==gen and r['label']==label]
            chosen+=sorted(candidates,key=lambda x:hashlib.sha256(('A01-case|'+x).encode()).hexdigest())[:16]
    dump(ROOT/'case_pool.json',{'ids':chosen,'selection_before_performance':True,
         'rule':'first16 IDs per generator/label sorted SHA256(A01-case|ID)',
         'display_model':'DDA S_R seed20261014 outer0 and same-fold Hx_LR; choose first repair and first new error from frozen pool, else first correct and first incorrect; do not choose best seed/detector'})
    folder=ROOT/'bootstrap';folder.mkdir(exist_ok=True)
    components=np.array(sorted({r['component_id'] for r in valid}));np.save(folder/'component_order.npy',components)
    weights=np.lib.format.open_memmap(folder/'component_weights.npy',mode='w+',dtype='uint16',shape=(2000,len(components)))
    rng=np.random.default_rng(20261019);prob=np.full(len(components),1/len(components))
    for offset in range(0,2000,32):
        w=rng.multinomial(len(components),prob,size=min(32,2000-offset));assert w.max()<=65535
        weights[offset:offset+len(w)]=w.astype(np.uint16)
    weights.flush()
    dump(folder/'provenance.json',{'replicates':2000,'seed':20261019,'components':len(components),'numpy':np.__version__,
          'RNG':type(rng.bit_generator).__name__,'algorithm':'rng.multinomial(G,np.full(G,1/G),size=min(32,remaining)) sequential batches; uint16 after max check',
          'component_order_sha256':sha(folder/'component_order.npy'),'weights_sha256':sha(folder/'component_weights.npy'),
          'all_methods_and_detectors_share_same_weights':True,'two_class_absent_resamples':'NaN, no redraw; count and report',
          'interpretation':'fixed models/thresholds external content uncertainty only; training/calibration/selection excluded; multiplicity uncorrected'})
    print('IMAGE_AND_COMPONENT_BOOTSTRAP_FROZEN',flush=True)

def full_freeze():
    from validate_reuse import validate_all
    validate_all()
    from a01_statistics import test_math
    dump(ROOT/'statistic_math_validation.json',test_math())
    image_lock=json.loads((ROOT/'image_lock.json').read_text())
    for name,expected in image_lock['image_code_sha256'].items():assert sha(ROOT/name)==expected,'Image code changed after freeze: '+name
    for name,key in [('config.json','config_sha256'),('data_manifest.jsonl','data_manifest_sha256'),('model_catalog.csv','model_catalog_sha256')]:
        assert sha(ROOT/name)==image_lock[key]
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'scripts').glob('*.py'))}
    snapshots={name:sha(ROOT/name) for name in ['config.json','model_catalog.csv','data_manifest.jsonl','case_pool.json','bootstrap/component_order.npy','bootstrap/component_weights.npy','bootstrap/provenance.json','image_lock.json','protocol.md','TASK_PROMPT.md','ARCHITECTURE_V2.md','HISTORICAL_COMMON_PROTOCOL.md','prior_delivery_anchor_validation.json','tensor_reuse_validation.json']}
    if (ROOT/'processing_failure_review.json').exists():
        for name in ['processing_failure_review.json','processing_failures.csv','coverage_by_generator.csv','PREPERFORMANCE_FAILURE_REVIEW.md']:
            snapshots[name]=sha(ROOT/name)
    effective={}
    if (ROOT/'reference_recovery_audit.json').exists():
        for name in ['reference_recovery_audit.json','REFERENCE_INTERRUPTION_RECOVERY.md','reference_progress_before_interruption.json']:
            snapshots[name]=sha(ROOT/name)
    if (ROOT/'resource_flow_control.jsonl').exists():
        snapshots['resource_flow_control.jsonl']=sha(ROOT/'resource_flow_control.jsonl')
        paused=json.loads((ROOT/'resource_paused_workers.json').read_text())
        assert paused.get('resumed')==True,'Resume all resource-paused workers before TEST scores'
        for name in ['resource_paused_workers.json','resource_restart_summary.json','RESOURCE_RECOVERY.md']:
            snapshots[name]=sha(ROOT/name)
    for det in DETECTORS:
        assert json.loads((ROOT/'features'/det/'summary.json').read_text())['status']=='COMPLETE'
        mask=np.load(ROOT/'features'/det/'main_valid.npy');effective[det]={'valid':int(mask.sum()),'total':len(mask),'mask_sha256':sha(ROOT/'features'/det/'main_valid.npy')}
    dump(ROOT/'preperformance_lock.json',{'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'test_performance_computed':False,
         'code_sha256':files,'input_sha256':snapshots,'effective_sets':effective,
         'primary_pairs':[['S_R','B0_raw_aligned'],['S_R','Hx_LR'],['S_R','S_X'],['S_R','S_J'],['S_R','D_R']],
         'supplementary_pairs':[['S_R','S_V'],['S_J','S_X'],['S_V','S_X'],['S_R','B0_raw_full']],
         'primary_metrics':['per_generator_AUC','macro_AUC','FPR','recall','bAcc'],'all_deterioration_and_failures_retained':True})
    print('ALL_CODE_AND_EFFECTIVE_SETS_FROZEN_BEFORE_TEST_SCORES',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='images':image_freeze()
    elif sys.argv[1]=='performance':full_freeze()
    else:raise ValueError(sys.argv[1])
