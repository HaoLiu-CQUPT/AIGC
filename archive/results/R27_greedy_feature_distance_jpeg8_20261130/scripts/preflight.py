from itertools import combinations
from pathlib import Path

from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from shared import DA, R21, dataset_inputs, development_reference, scaler_for
from distance import select

import numpy as np


def test_selector():
    size, width, count, gap = 100, 12, 4, 2
    rng = np.random.default_rng(20261130)
    points = rng.normal(size=(size, width, 4))
    distances = np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1)
    distances[-1] = 0
    threshold = 2.6
    picks, modes, applied, _ = select(distances, threshold, gap, count)
    all_paths = np.array([(0, *path) for path in combinations(range(1, width), count-1)
                          if np.diff((0, *path)).min() >= gap])
    brute = distances[:, all_paths[:, :-1], all_paths[:, 1:]].min(axis=2)
    assert np.array_equal(applied, np.minimum(brute.max(axis=1), threshold))
    assert set(modes) == {0, 1, 2}
    for dist, path, mode, value, scores in zip(distances, picks, modes, applied, brute):
        chosen = [0]
        while len(chosen) < count:
            last = chosen[-1]
            match = np.flatnonzero(dist[last, last+gap:] >= threshold)
            if not len(match):
                break
            chosen.append(last+gap+match[0])
        expected = chosen if len(chosen) == count else all_paths[np.flatnonzero(scores >= value)[0]]
        assert np.array_equal(expected, path)
        assert mode == (0 if len(chosen) == count else 1 if value == threshold else 2)


def main():
    lock()
    test_selector()
    identities = {}
    artifacts = {}
    for detector in CFG['detectors']:
        artifacts[detector] = {}
        for dataset in (DA, *CFG['datasets']):
            records, mask, _, folder, receipt = dataset_inputs(detector, dataset)
            fields = ('id', 'label', 'aligned_pixel_sha256', 'role' if dataset == DA else 'generator')
            identity = [tuple(row[field] for field in fields) for row in records]
            if dataset not in identities:
                identities[dataset] = identity, mask
            else:
                assert identity == identities[dataset][0] and np.array_equal(mask, identities[dataset][1])
            completion = metadata(folder/'completion.json')
            verified(folder/'contract.json', completion['contract_sha256'])
            if dataset == DA:
                scaler_for(detector)
                r08 = Path(CFG['r08'])
                assert receipt['manifest_sha256'] == metadata(r08/'sample_lock.json')['development_manifest_sha256']
                indices = np.flatnonzero(mask & np.asarray([r['role'] == 'validation' for r in records]))
                labels = np.asarray([records[i]['label'] for i in indices])
                development_reference(detector, indices, labels)
                cache = metadata(R21/'development_cache'/detector/'completion.json')
                assert cache['status'] == 'COMPLETE' and cache['manifest_sha256'] == receipt['manifest_sha256']
            else:
                summary = R21/'evaluation'/detector/dataset/'summary.json'
                prior = metadata(summary)
                assert prior['manifest_sha256'] == receipt['manifest_sha256']
                assert prior['scope_counts']['common'] == int(mask.sum())
                verified(summary.with_name('scores_and_choices.npz'), prior['files']['scores_and_choices.npz'])
            artifacts[detector][dataset] = receipt
        print('PREFLIGHT', detector, flush=True)
    dump(ROOT/'preflight.json', dict(status='PASSED', selector_exhaustive_small_cases=100, artifacts=artifacts,
         configuration_sha256=sha(ROOT/'config.json')))


if __name__ == '__main__':
    main()
