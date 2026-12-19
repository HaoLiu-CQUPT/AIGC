import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R31 = ROOT.with_name('R31_R29_Synthbuster_Chameleon_20261206')
sys.path.insert(0, str(R31/'scripts'))
from inputs import (ADAPTIVE, ALIGNED, R29, SEEDS, Forwarder, lock, models_for,
                    paths, r26, reference, scaler_for, score_key, read, dump, sha)
from report_run import collected, metric_cells
from external_score import run_shards, save_arrays
from frozen import configure_torch, score, METHOD
import pandas as pd


def run(dataset, detector):
    lock()
    configure_torch()
    records, ids, refs, receipt = reference(dataset, detector)
    archived, _ = collected(dataset, detector, ids, receipt['manifest_sha256'])
    np.testing.assert_array_equal(archived['index'], ids)
    models, pilot = models_for(detector)
    grid = np.array(pilot['qualities'], dtype='uint8')
    frozen = read(R29/'selection_freeze.json')['selection'][detector]['qualities']
    np.testing.assert_array_equal(grid, frozen)
    reuse = (archived['q'] == grid).all(axis=1)
    output = ROOT/'evaluation'/dataset/detector
    engine = Forwarder(detector, paths(detector, 'a01')[2])
    scaler = scaler_for(detector)

    def batch_score(indices):
        images = list(engine.workers.map(lambda i: r26.images(records[i])[2], indices))
        raw, original = engine.forward((image, 0) for image in images)
        np.testing.assert_allclose(raw, refs[ALIGNED, 0][np.searchsorted(ids, indices)], atol=2e-3, rtol=2e-4)
        _, features = engine.forward((image, int(q)) for image in images for q in grid)
        choices = np.broadcast_to(grid, (len(images), 8))
        return score(models, scaler, original, features.reshape(len(images), 8, -1), choices)

    check = np.flatnonzero(reuse)[:1]
    if len(check):
        fresh = batch_score(ids[check])
        for seed in SEEDS:
            np.testing.assert_allclose(fresh[seed], archived[score_key(ADAPTIVE, seed)][check], atol=0.025, rtol=0.001)

    def evaluate(indices):
        positions = np.searchsorted(ids, indices)
        result = {score_key(METHOD,s): archived[score_key(ADAPTIVE,s)][positions].copy() for s in SEEDS}
        todo = np.flatnonzero(~reuse[positions])
        for start in range(0, len(todo), 16):
            part = todo[start:start+16]
            predictions = batch_score(indices[part])
            for seed in SEEDS:
                result[score_key(METHOD,seed)][part] = predictions[seed]
        return dict(index=indices, **result), [], 0.

    fixed, summary = run_shards(ids, output, evaluate)
    engine.close()
    np.testing.assert_array_equal(ids, fixed['index'])
    save_arrays(output/'fixed_scores.npz', dict(q=grid, label=archived['label'], reused=reuse, **fixed))
    groups = np.array([records[i]['generator'] for i in ids]) if dataset=='synthbuster' else None
    rows = []
    scores = dict(refs)
    for seed in SEEDS:
        scores[METHOD,seed] = fixed[score_key(METHOD,seed)]
        scores[ADAPTIVE,seed] = archived[score_key(ADAPTIVE,seed)]
    for (method,seed), values in scores.items():
        for group, metrics in metric_cells(archived['label'], values, groups).items():
            rows.append(dict(dataset=dataset, detector=detector, group=group, method=method,
                             seed=seed, threshold_logit=0, **metrics))
    pd.DataFrame(rows).to_csv(output/'per_seed_metrics.csv',index=False)
    dump(output/'completion.json',dict(**summary, grid=frozen, exact_grid_reused=int(reuse.sum()),
         recomputed=int((~reuse).sum()), manifest_sha256=receipt['manifest_sha256'],
         scores_sha256=sha(output/'fixed_scores.npz'), metrics_sha256=sha(output/'per_seed_metrics.csv')))


if __name__ == '__main__':
    run(*sys.argv[1:])
