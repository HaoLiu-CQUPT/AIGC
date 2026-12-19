from argparse import ArgumentParser
from collections import defaultdict
import time

from r07_common import CFG, ROOT, dump, metadata, sha, verified
from shared import DA, Forwarder, dataset_inputs, original_logits, sigmoid
from crossing import bracket_search, first_crossing, qualities
from data import configure_torch

import numpy as np


def sample(records, valid):
    groups = defaultdict(dict)
    for index, row in enumerate(records):
        if valid[index] and row['role'] == 'train':
            groups[row['content_group']].setdefault(row['label'], index)
    eligible = sorted(group for group, members in groups.items() if set(members) == {0, 1})
    rng = np.random.default_rng(CFG['pilot_seed'])
    picked = rng.choice(eligible, CFG['pilot_groups'], replace=False)
    return np.asarray([groups[group][label] for group in picked for label in (0, 1)]), picked.tolist()


def measure_search(differences, threshold):
    counts = np.zeros(len(differences), dtype='int64')

    def measure(rows, q):
        counts[rows] += 1
        return differences[rows, 99-q]

    approximate = bracket_search(len(differences), measure, threshold, CFG['search_anchors'])
    return approximate, counts


def summarize(differences, labels, threshold):
    above = differences > threshold
    exact = first_crossing(differences, threshold)
    approximate, probes = measure_search(differences, threshold)
    absolute_error = np.abs(exact-approximate)
    valid = exact >= 8
    missed = valid & (approximate == 0)
    comparable = valid & (approximate > 0)
    by_label = {}
    for label in (0, 1):
        keep = labels == label
        by_label[str(label)] = dict(images=int(keep.sum()), exact_usable=int((valid & keep).sum()),
                                   within_3=int((comparable & (absolute_error <= 3) & keep).sum()),
                                   binary_missing_usable=int((missed & keep).sum()))
    return dict(images=len(labels), exact_crossings=int((exact > 0).sum()), exact_usable=int(valid.sum()),
                exact_below_8=int(((exact > 0) & ~valid).sum()), exact_match=int((comparable & (absolute_error == 0)).sum()),
                within_3=int((comparable & (absolute_error <= 3)).sum()), binary_fallback=int((approximate == 0).sum()),
                binary_found=int((approximate > 0).sum()), binary_missing_usable=int(missed.sum()),
                reversals=int((above[:, :-1] & ~above[:, 1:]).any(axis=1).sum()),
                mean_abs_q_error_when_both=float(absolute_error[comparable].mean()) if comparable.any() else None,
                mean_probes=float(probes.mean()), max_probes=int(probes.max()), by_label=by_label)


def main(detector):
    start = time.monotonic()
    records, valid, _, folder, receipt = dataset_inputs(detector, DA)
    indices, groups = sample(records, valid)
    original = original_logits(folder, len(records))[indices]
    engine = Forwarder(detector, folder)
    path = ROOT/'pilot'/detector
    path.mkdir(parents=True, exist_ok=True)
    matrix = np.empty((len(indices), 99), dtype='float32')
    fresh_original = np.empty(len(indices), dtype='float32')
    tick = time.monotonic()
    for offset in range(0, len(indices), 8):
        batch = engine.load(records, indices[offset:offset+8])
        assert all(error is None for _, _, error in batch), batch
        jobs = [(image, quality) for _, image, _ in batch for quality in (0, *range(99, 0, -1))]
        values, _ = engine.forward(jobs, return_features=False)
        values = values.reshape(len(batch), 100)
        fresh_original[offset:offset+len(batch)] = values[:, 0]
        matrix[offset:offset+len(batch)] = values[:, 1:]
        if offset % 32 == 0 or offset+len(batch) == len(indices):
            dump(path/'progress.json', dict(rows=offset+len(batch), total=len(indices),
                                           forward_seconds=time.monotonic()-tick))
    forward_seconds = time.monotonic()-tick
    replay = float(np.max(np.abs(fresh_original-original)))
    assert np.allclose(fresh_original, original, atol=4e-4, rtol=1e-4), (detector, replay)
    engine.close()
    differences = np.abs(sigmoid(matrix)-sigmoid(original[:, None]))
    labels = np.array([records[index]['label'] for index in indices])
    fit = np.arange(len(indices)) < len(indices)//2
    mean_curve = differences[fit].mean(axis=0)
    grid = []
    for d in CFG['thresholds']:
        q = int(first_crossing(mean_curve, d))
        stats = summarize(differences[fit], labels[fit], d)
        grid.append(dict(d=d, initial_quality=q, fit=stats))
    usable = [row for row in grid if row['initial_quality'] >= 8]
    fallback = not usable
    candidates = usable or grid
    chosen = max(candidates, key=lambda row: (
        40 <= row['initial_quality'] <= 90,
        min(part['within_3'] for part in row['fit']['by_label'].values()),
        row['fit']['within_3'],
        -abs(row['initial_quality']-65),
        row['d']))
    d, q = chosen['d'], chosen['initial_quality'] if not fallback else 75
    archive = path/'curves.npz'
    np.savez_compressed(archive, index=indices, label=labels, fit=fit,
                        original_logit=original, logits_q99_to_q1=matrix, mean_fit_difference=mean_curve)
    dump(path/'result.json', dict(status='COMPLETE', detector=detector, d=d, initial_quality=q,
         qualities=qualities(q).tolist(), threshold_grid=grid, fixed_start_fallback=fallback, search_anchors=CFG['search_anchors'],
         fit=chosen['fit'], audit=summarize(differences[~fit], labels[~fit], d), fit_groups=groups[:len(groups)//2],
         audit_groups=groups[len(groups)//2:], original_logit_max_abs_error=replay,
         manifest_sha256=receipt['manifest_sha256'], curves_sha256=sha(archive), forwards=len(indices)*100,
         forward_seconds=forward_seconds, seconds=time.monotonic()-start))


if __name__ == '__main__':
    for name, digest in metadata(ROOT/'pilot_code_lock.json')['files'].items():
        verified(ROOT/name, digest)
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('detector', choices=CFG['detectors'])
    main(parser.parse_args().detector)
