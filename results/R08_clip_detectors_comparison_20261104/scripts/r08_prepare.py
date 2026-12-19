from r07_common import *
from collections import Counter
import numpy as np

def main():
    lock()
    if (ROOT/'sample_lock.json').exists():
        for scope in ['development','external']:
            assert sha(ROOT/(scope+'_manifest.jsonl'))==json.loads((ROOT/'sample_lock.json').read_text())[scope+'_manifest_sha256']
        return
    dev=Path(CFG['development_source']);ext=Path(CFG['external_manifest_source'])
    assert json.loads((dev/'development_completion.json').read_text())['status']=='DEVELOPMENT_COMPLETE_EXTERNAL_NOT_RUN'
    dr=rows(dev/'data_manifest.jsonl');er=rows(ext/'data_manifest.jsonl')
    assert Counter(r['role'] for r in dr)=={'train':50000,'validation':5000} and len(er)==152581
    train_groups={r['content_group'] for r in dr if r['role']=='train'};val_groups={r['content_group'] for r in dr if r['role']=='validation'}
    assert train_groups.isdisjoint(val_groups)
    overlaps={}
    for key in ['file_sha256','aligned_pixel_sha256']:
        values={r[key] for r in er};bad={r['id'] for r in dr if r[key] in values};overlaps[key]=sorted(bad)
    assert not any(overlaps.values()),('known development/external exact overlap',overlaps)
    for scope,rs,reference_source in [('development',dr,SOURCE),('external',er,A01)]:
        wanted={r['id']:r for r in rs};found=set()
        for file in sorted((reference_source/'reference_shards').glob('*.jsonl')):
            for ref in rows(file):
                if ref['id'] not in wanted:continue
                r=wanted[ref['id']];assert r['file_sha256']==ref['file_sha256'] and r['aligned_pixel_sha256']==ref['aligned_pixel_sha256']
                assert ref.get('reference_ok'),ref['id']
                for k in ['R21_path','R21_sha256','R21_pixel_sha256']:r[k]=ref[k]
                found.add(ref['id'])
        assert found==set(wanted),('missing references',scope,len(set(wanted)-found))
        for i,r in enumerate(rs):r['index']=i
        (ROOT/(scope+'_manifest.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8')
    # R07 trainer-compatible path; the original R07 manifest remains untouched.
    (ROOT/'data_manifest.jsonl').write_bytes((ROOT/'development_manifest.jsonl').read_bytes())
    dump(ROOT/'sample_lock.json',dict(status='LOCKED',development_manifest_sha256=sha(ROOT/'development_manifest.jsonl'),external_manifest_sha256=sha(ROOT/'external_manifest.jsonl'),manifest_sha256=sha(ROOT/'data_manifest.jsonl'),train_images=50000,validation_images=5000,train_groups=len(train_groups),validation_groups=len(val_groups),external_images=152581,historical_excluded=17,new_exact_overlap=overlaps,calibration_used=False,source_development_manifest_sha256=sha(dev/'data_manifest.jsonl'),source_external_manifest_sha256=sha(ext/'data_manifest.jsonl'),audit_limit='inherited R05/R07 audit plus known exact file/aligned pixel check; official detector training per-image manifests unavailable'))
    print('PREPARED 50000 train / 5000 validation; 152581 external; calibration unused',flush=True)
if __name__=='__main__':main()
