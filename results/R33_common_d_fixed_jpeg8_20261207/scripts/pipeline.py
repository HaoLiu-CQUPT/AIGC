"""Run development using the original R21 scheduler and freeze the winning candidate."""

import fcntl
from fractions import Fraction
import importlib.util
import os
from pathlib import Path
import traceback

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified
from shared import DA, R21, dataset_inputs
from prepare import configurations, signature

import numpy as np
import pandas as pd
from statistics_r21 import COUNTS, RATES, classify_metrics


def upstream(root, script):
    relative = f'scripts/{script}.py'
    path = verified(root/relative, metadata(root/'code_lock.json')['files'][relative])
    spec = importlib.util.spec_from_file_location(f'{root.name}_{script}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = upstream(R21, 'pipeline')


def preflight():
    path = ROOT.with_name('R32_common_d_fixed_jpeg8_20261207')/'followup_d09_d08'/'selection.json'
    receipt = metadata(verified(path, CFG['candidate_receipt_sha256']))
    assert receipt['eligible_common_d'] == CFG['candidates']
    assert receipt['source_curve_sha256'] == CFG['candidate_curve_sha256']
    for detector in CFG['detectors']:
        for tag, grid in configurations(detector).items():
            d = int(tag[1:])/100
            row, = [row for row in receipt['table'] if (row['detector'], row['d']) == (detector, d)]
            assert row['status'] == 'eligible' and tuple(row['qualities']) == grid


def freeze():
    references = upstream(Path(CFG['r29']), 'report')
    scores, deltas, training = [], [], []
    candidate_delta = {f'd{round(d*100):02}': {} for d in CFG['candidates']}
    catalog = {d:{} for d in candidate_delta}
    for detector in CFG['detectors']:
        records, valid, _, _, manifest = dataset_inputs(detector, DA)
        indices = np.flatnonzero(valid & np.array([r['role'] == 'validation' for r in records]))
        labels = np.array([records[i]['label'] for i in indices])
        assert np.bincount(labels).tolist() == [2500, 2500]
        prior = {key: classify_metrics(labels, logits) for key, logits in
                 references.development_baselines(detector, records, indices, labels).items()}
        scores.extend(dict(detector=detector, method=method, seed=seed, **metrics)
                      for (method, seed), metrics in prior.items())
        native = prior[references.NATIVE, 0]
        aliases = metadata(ROOT/f'training_summary_{detector}.json')['candidates']
        for variant, grid in configurations(detector).items():
            actual = aliases[variant]
            pooled = []
            catalog[variant][detector] = []
            for seed in CFG['seeds']:
                folder = ROOT/'tasks'/detector/f'{actual}_seed{seed}'
                result = metadata(folder/'result.json')
                assert result['status'] == 'COMPLETE' and tuple(result['qualities']) == grid
                assert result['selection_sha256'] == signature(detector, grid)
                assert result['manifest'] == manifest['manifest_sha256']
                for name, digest in result['files'].items():
                    verified(folder/name, digest)
                with np.load(folder/'validation.npz') as saved:
                    assert np.array_equal(saved['index'], indices) and np.array_equal(saved['label'], labels)
                    assert np.all(saved['q'] == np.asarray(grid))
                    metrics = classify_metrics(labels, saved['score'])
                task_data = dict(result, task=folder.relative_to(ROOT).as_posix())
                catalog[variant][detector].append(task_data)
                training.append(dict(candidate=variant, reused=actual != variant,
                                     **{key:value for key,value in task_data.items() if key not in ('files','validation_metrics')}))
                scores.append(dict(detector=detector, method=variant, seed=seed, **metrics))
                for (method, ref_seed), ref in prior.items():
                    if ref_seed in (0, seed):
                        deltas.append(dict(detector=detector, method=variant, seed=seed,
                                           reference=method, reference_seed=ref_seed,
                                           **{f'delta_{k}':metrics[k]-ref[k] for k in (*COUNTS, *RATES)}))
                pooled.append(Fraction(metrics['TN']+metrics['TP']-native['TN']-native['TP'], len(labels)))
            candidate_delta[variant][detector] = sum(pooled)/len(pooled)
    def rank(tag):
        values = list(candidate_delta[tag].values())
        return sum(v > 0 for v in values), min(values), sum(values)/len(values), int(tag[1:])
    winner = max(candidate_delta, key=rank)
    comparison = [dict(candidate=tag, d=int(tag[1:])/100, positive_detectors=rank(tag)[0],
                       worst_delta_BACC=float(rank(tag)[1]), mean_delta_BACC=float(rank(tag)[2]),
                       **{d:float(v) for d,v in values.items()}) for tag, values in candidate_delta.items()]
    pd.DataFrame(comparison).to_csv(ROOT/'candidate_comparison.csv', index=False)
    pd.DataFrame(scores).to_csv(ROOT/'development_per_seed_metrics.csv', index=False)
    pd.DataFrame(deltas).to_csv(ROOT/'development_per_seed_paired_differences.csv', index=False)
    pd.DataFrame(training).to_csv(ROOT/'training_details.csv', index=False)
    histories = []
    for row in {row['task']:row for row in training}.values():
        frame = pd.read_csv(ROOT/row['task']/'history.csv')
        histories.append(frame.assign(detector=row['detector'], variant=row['variant'], seed=row['seed']))
    pd.concat(histories).to_csv(ROOT/'epoch_metrics.csv', index=False)
    pd.DataFrame(scores).groupby(['detector','method'], as_index=False)[[*COUNTS,*RATES]].mean().to_csv(
        ROOT/'development_seed_mean_metrics.csv', index=False)
    pd.DataFrame(deltas).groupby(['detector','method','reference'], as_index=False)[
        [f'delta_{k}' for k in (*COUNTS,*RATES)]].mean().to_csv(ROOT/'development_seed_mean_paired_differences.csv', index=False)
    dump(ROOT/'model_catalog.json', catalog)
    dump(ROOT/'development_freeze.json', dict(
        status='FROZEN', UTC=utc(), selected_candidate=winner, d=int(winner[1:])/100, comparison=comparison,
        qualities={d:list(configurations(d)[winner]) for d in CFG['detectors']},
        unique_training_tasks=len(histories), catalog_sha256=sha(ROOT/'model_catalog.json'),
        candidate_comparison_sha256=sha(ROOT/'candidate_comparison.csv'),
        selection_receipt_sha256=CFG['candidate_receipt_sha256']))


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dump(ROOT/'launch.json', dict(pid=os.getpid(), UTC=utc(), code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            preflight()
            jobs = [runner.task(f'train_{d}', 'train.py', [d], f'training_summary_{d}.json') for d in CFG['detectors']]
            runner.run_group('DEVELOPMENT', jobs)
            if not (ROOT/'development_freeze.json').exists():
                freeze()
            runner.state('DEVELOPMENT_FROZEN')
        except Exception:
            failure = traceback.format_exc()
            dump(ROOT/'failure.json', dict(UTC=utc(), traceback=failure))
            runner.state('DEVELOPMENT_FAILED', traceback=failure)
            raise


if __name__ == '__main__':
    main()
