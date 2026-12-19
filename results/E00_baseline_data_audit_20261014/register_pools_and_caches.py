"""Register already viewed IDs and additional archived cache schemas; no scoring."""
import csv, json, hashlib, math
from pathlib import Path
from collections import Counter
O=Path(__file__).resolve().parent; R=O.parent
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (O/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
seen=[]
for x in read(R/'unseen_generator_20261008/scores/development/npr_pilot.csv')+read(R/'unseen_generator_20261008/scores/development/npr_confirm.csv'):
    if x['variant']=='original':seen.append(dict(pool='COCO_development',id=x['id'],content_id='COCO:'+x['base_image_id'],group=x['group'],label=x['label'],source_path=x['path'],sha256='',status='development_seen'))
for x in read(R/'five_response_coco_locked_20261013/scores/npr_locked.csv'):
    if x['variant']=='original':seen.append(dict(pool='COCO_locked',id=x['id'],content_id='COCO:'+x['base_image_id'],group=x['group'],label=x['label'],source_path=x['path'],sha256='',status='retrospective_seen'))
for x in read(R/'unseen_generator_20261008/inputs/test/data_manifest.csv'):
    seen.append(dict(pool='EvalGEN_all_including_Flux',id=x['id'],content_id=x['content_id'],group=x['group'],label=x['label'],source_path=x['source'],sha256=x['sha256'],status='retrospective_seen'))
for x in read(R/'aigc_classic_20261010/selection.csv'):
    seen.append(dict(pool='AIGC_fixed_sample_including_ProGAN',id=x['id'],content_id='UNVERIFIED:'+x['id'],group=x['group'],label=x['label'],source_path=x['relative_path'],sha256=x['sha256'],status='retrospective_seen'))
write('seen_pool_ids.csv',seen)
poolrows=[
dict(pool='COCO_development',status='development_seen',size='2400 unique image IDs before base decontamination; 2257 retained',content='2010 COCO base IDs',family='SD2.1/SD3.5/FLUX.1',real_source='COCO-val2017',allowed_use='development only; common group folds',unresolved='near-duplicates across base IDs not exhaustively verified'),
dict(pool='COCO_locked',status='retrospective_seen',size='4000 images',content='1000 paired COCO base IDs; dev overlap 0',family='SD2.1/SD3.5/FLUX.1',real_source='COCO-val2017',allowed_use='frozen retrospective pressure diagnostic only',unresolved='not a new blind test; includes prior matrix selected IDs'),
dict(pool='EvalGEN_all_including_Flux',status='retrospective_seen',size='57288 total; 46228 strict-four plus shared Real',content='553 GenEval prompt groups + 1990 COCO Real IDs',family='GoT/Infinity/NOVA/OmniGen/Flux',real_source='COCO-val2017',allowed_use='retrospective only; shared Real once; prompt cross-family grouping',unresolved='source format/size confounding; Flux near-family; detector pretraining overlap unknown'),
dict(pool='AIGC_fixed_sample_including_ProGAN',status='retrospective_seen',size='1600 total; 1400 non-ProGAN main subset',content='fixed 100 Real + 100 Fake per each of 8 groups',family='ProGAN/BigGAN/ADM/Glide/Midjourney/SD1.4/SDXL/Wukong',real_source='benchmark per-group Real',allowed_use='retrospective only; all viewed cases remain seen',unresolved='cross-group Real duplication/content grouping and near-duplicates require audit; format/size tied to label'),
dict(pool='matrix_smoke_and_main_manifest',status='historical_viewed_or_selected',size='see remote matrix manifest inventory',content='selected from old locked pool',family='same COCO families; cached references separately audited',real_source='COCO-val2017',allowed_use='implementation diagnostic only',unresolved='cannot relabel selected main IDs as new blind pool; blocked status must be rechecked'),
dict(pool='N-content',status='proposal_unverified_NOT_blind',size='target >=1000 independent content groups; actual 0 verified',content='fresh images/captions outside all prior COCO/GenEval/benchmark IDs and near-duplicate components',family='first keep development families fixed to isolate content shift',real_source='initial source-matched independent collection',allowed_use='future held-out confirmation after provenance/dedup/seal; no development access',unresolved='files, licensing, lineage, hashes, capture history, prompts and overlap all unverified'),
dict(pool='N-family',status='proposal_unverified_NOT_blind',size='target >=2 withheld families and >=500 content groups/family; actual 0 verified',content='disjoint content/prompt components from development and calibration',family='withhold newly verified lineages outside all development families; old EvalGEN is already viewed',real_source='same frozen Real controls once per comparison',allowed_use='future family-isolation test after sealing',unresolved='no concrete family archive verified; paired content must also be held out; detector training unknown'),
dict(pool='N-real-source',status='proposal_unverified_NOT_blind',size='target >=2 independent non-COCO real sources; actual 0 verified',content='new photographer/session/event groups isolated from DEV/CAL/other pools',family='hold frozen Fake pool fixed for Real-source contrast',real_source='authorized camera originals and independently sourced web/camera images; grouped by origin',allowed_use='future false-positive stress test, not model selection',unresolved='source rights, provenance, geometry/compression and duplicate relations unverified'),
dict(pool='CAL-independent',status='proposal_unverified_NOT_calibration_ready',size='target >=3000 Real, preferably 5000+ for 1% tail; actual 0 verified',content='independent photographers/events/prompts and near-duplicate components from DEV and all E10 pools',family='no model selection; optional prespecified Fake diagnostics only',real_source='target-use Real mixture fixed before thresholding',allowed_use='freeze model first; threshold only; cannot reuse for tuning or final-test reporting',unresolved='not available; current fallback 569 development OOF Real; no guaranteed test FPR'),
]
write('evaluation_pool_registry.csv',poolrows)
cache=[]
for sub in ['dda_vote_20261010/source/features','dda_five_response_evalgen_20261013/scores','aigc_classic_20261010/scores']:
    for p in sorted((R/sub).glob('*.csv')):
        if 'predictions' in p.name:continue
        rows=read(p);fields=list(rows[0]);raw='logit' in fields
        if raw:assert all(math.isfinite(float(x['logit'])) for x in rows)
        cache.append(dict(path=str(p.resolve()),sha256=sha(p),rows=len(rows),images=len({x['id'] for x in rows}),raw_logit='YES' if raw else 'NO_SIGMOID_ONLY',variants='|'.join(sorted({x.get('variant','wide_four_branch') for x in rows})),fields='|'.join(fields),saturation_exact_0_1=sum(float(x[k]) in (0.,1.) for x in rows for k in ['fake_score','s_x','s_jx','s_rx','s_jrx'] if k in x)))
write('additional_local_cache_inventory.csv',cache)
print('seen-ID records',len(seen),'pool registrations',len(poolrows),'additional caches',len(cache))
if __name__=='__main__':pass
