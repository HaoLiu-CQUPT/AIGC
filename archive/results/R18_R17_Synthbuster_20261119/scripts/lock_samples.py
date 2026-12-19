from collections import defaultdict

import numpy as np

from inputs import read, residual_folder, source_rows, verified
from r07_common import CFG, ROOT, dump, lock, sha


def main():
    lock()
    records, scopes = source_rows()
    candidates = np.logical_or.reduce(list(scopes.values()))
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row['prompt_id']].append(i)
    excluded = defaultdict(list)
    data = read(ROOT/'preflight.json')
    for detector in CFG['detectors']:
        folder = residual_folder(detector)
        result = read(folder/'completion.json')
        assert result['status']=='COMPLETE' and result['detector_unchanged']
        assert result['manifest_sha256']==data['manifest_sha256']
        valid = np.load(verified(folder/'valid.npy',result['valid_sha256']))
        assert valid.shape==candidates.shape and not (valid & ~candidates).any()
        failed = {r['index']:r['error'] for r in result['failures']}
        assert set(np.flatnonzero(candidates & ~valid))==set(failed)
        for i, reason in failed.items():
            excluded[records[i]['prompt_id']].append(dict(detector=detector,index=i,
                                                          sample_id=records[i]['id'],reason=reason))
    combined = np.ones(len(records),bool)
    for group in excluded:
        combined[groups[group]] = False
    receipts = {}
    out = ROOT/'scope_masks'
    out.mkdir(exist_ok=True)
    for name, original in scopes.items():
        mask = original & combined
        n = int(mask.sum())
        assert n>=0.99*int(original.sum()) and n%10==0
        assert all(mask[ix].all() or not mask[ix].any() for ix in groups.values())
        dest = out/f'{name}.npy'
        np.save(dest,mask)
        receipts[name] = dict(rows=n,real=n//10,fake=n//10*9,sha256=sha(dest))
    dump(ROOT/'processing_exclusions.json',dict(prompt_groups=len(excluded),failures=excluded))
    dump(ROOT/'sample_lock.json',dict(status='LOCKED',scopes=receipts,
                                      source_manifest_sha256=data['manifest_sha256'],
                                      residual_prompt_exclusions=len(excluded)))


if __name__=='__main__':
    main()
