import math
from collections import Counter,defaultdict
import numpy as np,joblib
from common import *
ids=read(FROZEN/'development_ids.csv');ident={r['id']:r for r in ids};cache=read(ROOT/'shared_raw_logits.csv')
assert len(cache)==9028 and Counter(r['branch'] for r in cache)=={'x':2257,'J80':2257,'R21':2257,'J80R21':2257}
assert len({(r['id'],r['branch']) for r in cache})==9028
assert set(r['id'] for r in cache)==set(ident)
cfg=load(ROOT/'config.json')
assert all(r['checkpoint_sha256']==cfg['checkpoint_sha256'] and r['preprocess_sha256']==cfg['preprocess_sha256'] for r in cache)
outer=read(ROOT/'outer_predictions.csv');inner=read(ROOT/'inner_oof_predictions.csv');ths=read(ROOT/'thresholds.csv');innerby=defaultdict(list)
for r in inner:
 assert int(ident[r['id']]['outer_fold'])!=int(r['outer_fold'])
 innerby[(r['method'],r['outer_fold'])].append(r)
for r in ths:
 rs=innerby[(r['method'],r['outer_fold'])];real=[s for s in rs if s['label']=='0'];assert len({s['id'] for s in rs})==len(rs)
 t=float(r['threshold']);fp=sum(float(s['score'])>t for s in real)
 assert len(real)==int(r['real_count']) and fp==int(r['source_FP_count']) and fp<=math.floor(.05*len(real))
 assert t==sorted(float(s['score']) for s in real)[len(real)-1-math.floor(.05*len(real))]
lookup={(r['method'],r['outer_fold']):r for r in ths}
for r in outer:
 assert int(r['outer_fold'])==int(ident[r['id']]['outer_fold'])
 assert float(r['threshold'])==float(lookup[(r['method'],r['outer_fold'])]['threshold'])
 assert int(r['prediction'])==int(float(r['score'])>float(r['threshold']))
counts=Counter(r['method'] for r in outer);assert all(v==2257 for v in counts.values())
assert all(len({r['id'] for r in outer if r['method']==method})==2257 for method in counts)
basegroups={r['base_id'] for r in ids};assert len(basegroups)==2010
assert sha(FROZEN/'group_folds.csv')==cfg['fold_sha256']
assert load(ROOT/'duplicate_review.json')['training_allowed']
score=load(ROOT/'score_summary.json');assert score['shared_cache_sha256']==sha(ROOT/'shared_raw_logits.csv')
assert score['forward_calls_single_image_branch']==len(read(ROOT/'unique_forward_scores.csv'))
assert score['forward_calls_single_image_branch']+len(read(ROOT/'tensor_reuse_proof.csv'))==11285
dump(ROOT/'validation.json',{'passed':True,'four_branch_complete':True,'E00_ids_folds_preserved':True,'outer_training_only_threshold_sources':True,'order_statistic_5_percent_rule':True,'strict_score_gt_threshold':True,'outer_predictions_once_per_id_per_method':True,'weight_preprocessing_hashes_consistent':True,'forward_reuse_accounting':True,'failures':0})
print('VALIDATION_PASS',flush=True)
