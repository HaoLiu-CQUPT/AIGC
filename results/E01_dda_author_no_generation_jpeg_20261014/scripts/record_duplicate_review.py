from datetime import datetime,timezone
from common import *
p=load(ROOT/'prepare_summary.json');exact=read(ROOT/'cross_base_exact_duplicates.csv');near=read(ROOT/'near_duplicate_candidates.csv')
assert p['status']=='READY_FOR_DUPLICATE_REVIEW' and not exact and not near
dump(ROOT/'duplicate_review.json',{'training_allowed':True,'reviewed_at_utc':datetime.now(timezone.utc).isoformat(),'reviewer':'Codex E01 protocol review','candidate_sha256':sha(ROOT/'near_duplicate_candidates.csv'),'exact_manifest_sha256':sha(ROOT/'cross_base_exact_duplicates.csv'),'full_and_aligned_views':True,'cross_base_exact_relations':0,'near_duplicate_candidates':0,'confirmed_cross_base_relations':0,'protocol_version':'E00-v1-aligned','fold_action':'preserve original common E00 folds; no exclusions','summary':'full/aligned两视野跨base精确重复为0；穷尽pHash≤8或dHash≤6筛查候选为0，无候选需要人工图像判读，无已确认跨base内容连通关系。语义关系不能由此穷尽排除。'})
old={r['id']:r for r in read(FROZEN/'original_preprocess_equivalence.csv') if r['detector']=='dda_author'}
additional=[r for r in read(ROOT/'tensor_equivalence.csv') if r['geometry_changed']=='True' and r['identical_bytes']=='True' and old[r['id']]['original_preprocess_identical_by_coordinates']!='True']
write(ROOT/'additional_tensor_equivalences.csv',additional,['id','base_id','geometry_changed','aligned_tensor_sha256','full_tensor_sha256','identical_bytes'])
print('DUPLICATE_REVIEW_COMPLETE',len(additional),'additional full/aligned equivalences')
