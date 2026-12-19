from r07_common import *
import numpy as np
from collections import Counter
def main():
    lock()
    if (ROOT/'sample_lock.json').exists():assert sha(ROOT/'data_manifest.jsonl')==json.loads((ROOT/'sample_lock.json').read_text())['manifest_sha256'];return
    assert sha(SOURCE/'data_manifest.jsonl')==json.loads((SOURCE/'audit_summary.json').read_text())['manifest_sha256']
    source=rows(SOURCE/'data_manifest.jsonl');basevalid=np.load(SOURCE/'common_valid.npy');groups=set(json.loads((SOURCE/'training_subsets.json').read_text())[str(CFG['train_target'])]['group_ids'])
    selected=[dict(r,R05_index=i) for i,r in enumerate(source) if basevalid[i] and (r['role']=='validation' or (r['role']=='train' and r['content_group'] in groups))]
    assert len(selected)==55000 and Counter(r['role'] for r in selected)=={'train':50000,'validation':5000}
    calgroups={r['content_group'] for r in source if r['role']=='calibration'};trgroups={r['content_group'] for r in selected if r['role']=='train'};vagroups={r['content_group'] for r in selected if r['role']=='validation'}
    assert trgroups.isdisjoint(vagroups) and (trgroups|vagroups).isdisjoint(calgroups)
    for i,r in enumerate(selected):r['index']=i
    (ROOT/'data_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    deps={str(SOURCE/'data_manifest.jsonl'):sha(SOURCE/'data_manifest.jsonl'),str(SOURCE/'training_subsets.json'):sha(SOURCE/'training_subsets.json')}
    for det in CFG['detectors']:
        folder=SOURCE/'features'/det;summary=json.loads((folder/'summary.json').read_text())
        assert sha(folder/'features.npy')==summary['feature_array_sha256'];assert sha(folder/'contract.json')==summary['contract_sha256']
        deps[str(folder/'features.npy')]=summary['feature_array_sha256'];deps[str(folder/'contract.json')]=summary['contract_sha256']
    dump(ROOT/'sample_lock.json',dict(status='LOCKED',manifest_sha256=sha(ROOT/'data_manifest.jsonl'),rows=len(selected),train_images=50000,validation_images=5000,train_groups=len(trgroups),validation_groups=len(vagroups),calibration_images_used=0,source='R05 audited DDA COCO-SD-2; prior exclusions retained; not a new full external independence audit',dependencies=deps))
if __name__=='__main__':main()
