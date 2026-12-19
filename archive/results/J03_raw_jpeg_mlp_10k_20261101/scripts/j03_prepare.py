from j03_common import *
import numpy as np
from collections import Counter
def main():
 if (ROOT/'sample_lock.json').exists():return
 checklock();start=time.time();status('PREPARE')
 audit=json.loads((R05/'audit_summary.json').read_text());assert sha(R05/'data_manifest.jsonl')==audit['manifest_sha256']
 rr=rows(R05/'data_manifest.jsonl');sub=json.loads((R05/'training_subsets.json').read_text())['10000'];groups=set(sub['group_ids'])
 selected=[dict(r,R05_index=r['index']) for r in rr if r['role']!='train' or r['content_group'] in groups]
 assert len(selected)==20000
 # Reuse and verify the exact R05 candidates screened by J02, not only a directory-name claim.
 candidates={r['id']:r for r in rows(R05/'audit_manifest.jsonl') if r.get('decode_ok')}
 assert len(candidates)==json.loads((J02/'audit_summary.json').read_text())['reference_R05']
 assert all(r['id'] in candidates and r['file_sha256']==candidates[r['id']]['file_sha256'] for r in selected)
 small=set();n=0
 for g in sorted(groups,key=lambda s:hashlib.sha256(('J03-small|'+s).encode()).hexdigest()):
  count=sum(r['content_group']==g for r in selected if r['role']=='train')
  if n+count>1320:continue
  small.add(g);n+=count
  if n==1320:break
 assert n==1320
 role_groups={role:{r['content_group'] for r in selected if r['role']==role} for role in ['train','validation','calibration']}
 assert role_groups['train'].isdisjoint(role_groups['validation']) and role_groups['train'].isdisjoint(role_groups['calibration']) and role_groups['validation'].isdisjoint(role_groups['calibration'])
 for i,r in enumerate(selected):r['index']=i;r['small_train']=r['role']=='train' and r['content_group'] in small
 (ROOT/'data_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
 deps={str(p):sha(p) for p in [R05/'data_manifest.jsonl',R05/'audit_manifest.jsonl',R05/'training_subsets.json',J02/'audit_summary.json',J02/'sample_lock.json']}
 for d in CFG['detectors']:
  p=R05/'features'/d;meta=json.loads((p/'summary.json').read_text());assert sha(p/'raw_logits.npy')==meta['raw_array_sha256']
  z=np.load(p/'raw_logits.npy',mmap_mode='r');assert np.isfinite(z[[r['R05_index'] for r in selected]]).all()
  deps[str(p/'raw_logits.npy')]=meta['raw_array_sha256'];deps[str(p/'contract.json')]=sha(p/'contract.json')
 summary=[]
 for role in role_groups:
  rs=[r for r in selected if r['role']==role]
  summary.append(dict(role=role,images=len(rs),groups=len(role_groups[role]),labels=dict(Counter(r['label'] for r in rs)),generators=dict(Counter(r['group'] for r in rs))))
 summary.append(dict(role='nested_small_train',images=n,groups=len(small)))
 dump(ROOT/'sample_lock.json',dict(status='LOCKED',rows=len(selected),manifest_sha256=sha(ROOT/'data_manifest.jsonl'),roles=summary,dependencies=deps,prior_audit='R05 exact/strict near A01+old-development exclusion; J02 selected GenImage screened vs all66001 readable R05 candidates',seconds=time.time()-start))
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
