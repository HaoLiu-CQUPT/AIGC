import numpy as np

from inputs import SCOPE_NAMES, part_dir, read, records, shard_ranges, verified
from r07_common import CFG, ROOT, dump, lock, sha


def main():
    lock()
    audited = read(ROOT/'audit_lock.json')
    manifest = records()
    sizes = shard_ranges(len(manifest))
    valid = np.ones(len(manifest),bool)
    failures = []
    for detector in CFG['detectors']:
        contract = None
        for shard,(start,end) in enumerate(sizes):
            folder = part_dir(detector,shard)
            item = read(folder/'completion.json')
            assert item['status']=='COMPLETE' and item['detector_unchanged'] and item['detector']==detector
            assert (item['start'],item['end'])==(start,end) and item['manifest_sha256']==audited['manifest_sha256']
            locked = read(verified(folder/'contract.json',item['files']['contract.json']))
            if contract is None:
                contract = locked
            assert locked==contract
            effective = np.load(verified(folder/'valid.npy',item['files']['valid.npy']))
            assert effective.shape==(end-start,) and np.count_nonzero(effective)==item['valid']
            valid[start:end] &= effective
            failures.extend(dict(row,detector=detector) for row in item['failures'])
    y = np.array([r['label'] for r in manifest])
    other = np.asarray([bool(r['overlap_flags']) for r in manifest])
    assert set(np.flatnonzero(~valid))=={r['index'] for r in failures}
    assert valid.mean()>=.99
    out = ROOT/'scope_masks'
    out.mkdir(exist_ok=True)
    scopes = {}
    for scope,mask in zip(SCOPE_NAMES,[valid,valid & ~other]):
        counts = np.bincount(y[mask],minlength=2)
        assert min(counts)>0
        path = out/f'{scope}.npy'
        np.save(path,mask)
        scopes[scope] = dict(rows=int(counts.sum()),real=int(counts[0]),fake=int(counts[1]),sha256=sha(path))
    dump(ROOT/'processing_exclusions.json',dict(unique_rows=int((~valid).sum()),failures=failures))
    dump(ROOT/'sample_lock.json',dict(status='LOCKED',scopes=scopes,
                                      manifest_sha256=audited['manifest_sha256'],
                                      processing_exclusions=int((~valid).sum())))


if __name__=='__main__':
    main()
