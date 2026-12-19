"""Audit the R29 measurements and apply the two preregistered common d values."""

import csv
from pathlib import Path
import sys
import time

import numpy as np

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified


R29 = Path(CFG['r29'])
DET_NAMES = {
    'dda': 'DDA', 'univfd': 'UnivFD', 'rine4': 'RINE',
    'fatformer': 'FatFormer', 'c2pclip': 'C2P-CLIP',
}
QUALITY_AXIS = np.arange(99, 0, -1)
SAMPLE_FIELDS = ('index', 'id', 'label', 'content_group', 'file_sha256', 'aligned_pixel_sha256')


def measurements():
    for name, digest in metadata(R29/'pilot_code_lock.json')['files'].items():
        verified(R29/name, digest)
    sys.path.append(str(R29/'scripts'))
    from pilot import sample
    from shared import DA, dataset_inputs, original_logits, sigmoid

    curves = {}
    shared_sample = None
    provenance = {}
    for detector in DET_NAMES:
        archive = R29/'pilot'/detector/'curves.npz'
        result_file = archive.with_name('result.json')
        result = metadata(result_file)
        assert (result['status'], result['detector'], result['forwards']) == ('COMPLETE', detector, 20000)
        records, valid, _, folder, receipt = dataset_inputs(detector, DA)
        assert receipt['manifest_sha256'] == result['manifest_sha256']
        expected_indices, expected_groups = sample(records, valid)
        groups = result['fit_groups'] + result['audit_groups']
        assert groups == expected_groups and len(set(groups)) == 100
        assert all(row['role'] in ('train', 'validation') for row in records)
        train_groups = {row['content_group'] for row in records if row['role'] == 'train'}
        val_groups = {row['content_group'] for row in records if row['role'] == 'validation'}
        assert len(records) == 55000 and sum(row['role'] == 'train' for row in records) == 50000
        assert not train_groups & val_groups

        with np.load(verified(archive, result['curves_sha256']), allow_pickle=False) as cached:
            indices = cached['index']
            assert indices.shape == (200,) and len(set(indices)) == 200
            np.testing.assert_array_equal(indices, expected_indices)
            records_sample = [{key: records[index][key] for key in SAMPLE_FIELDS} for index in indices]
            assert all(valid[index] and records[index]['role'] == 'train' for index in indices)
            assert [(row['content_group'], row['label']) for row in records_sample] == [
                (group, label) for group in groups for label in (0, 1)
            ]
            if shared_sample is None:
                shared_sample = records_sample
            assert shared_sample == records_sample, detector
            np.testing.assert_array_equal(cached['label'], [row['label'] for row in records_sample])
            np.testing.assert_array_equal(cached['fit'], np.arange(200) < 100)
            original = cached['original_logit']
            matrix = cached['logits_q99_to_q1']
            assert original.shape == (200,) and matrix.shape == (200, 99)
            assert np.isfinite(original).all() and np.isfinite(matrix).all()
            np.testing.assert_array_equal(original, original_logits(folder, len(records))[indices])
            deltas = np.abs(sigmoid(matrix) - sigmoid(original[:, None]))
            np.testing.assert_array_equal(deltas[:100].mean(axis=0), cached['mean_fit_difference'])
            curves[detector] = deltas.mean(axis=0)

        contract = verified(folder/'contract.json', metadata(folder/'completion.json')['contract_sha256'])
        original_score_contract = metadata(contract)
        provenance[detector] = dict(
            archive=str(archive), archive_sha256=sha(archive), result_sha256=sha(result_file),
            manifest_sha256=receipt['manifest_sha256'], valid_sha256=receipt['valid_sha256'],
            original_score_contract_sha256=sha(contract),
            frozen_checkpoint_sha256=original_score_contract['checkpoint_sha256'],
            R29_original_replay_max_abs_logit_difference=result['original_logit_max_abs_error'],
            R29_forward_seconds=result['forward_seconds'],
            train_images=50000, validation_images=5000,
            train_content_groups=len(train_groups), validation_content_groups=len(val_groups),
        )
    return curves, shared_sample, provenance


def selection(curves):
    from crossing import first_crossing, qualities

    assert qualities(70).tolist() == [70, 60, 50, 40, 31, 21, 11, 1]
    table = []
    for detector, curve in curves.items():
        for d in CFG['candidate_d']:
            q = int(first_crossing(curve, d))
            at_crossing = float(curve[99-q]) if q else None
            before = float(curve[98-q]) if 0 < q < 99 else None
            grid = qualities(q).tolist() if q >= 8 else None
            assert grid is None or (len(set(grid)) == 8 and (grid[0], grid[-1]) == (q, 1))
            assert not q or (at_crossing > d and (before is None or before <= d))
            status = 'eligible' if q >= 8 else 'crossing_below_q8' if q else 'no_crossing'
            table.append(dict(
                detector=detector, d=d, Q_star=q or None, scan_starts_at_crossing=q == 99,
                previous_Q=q+1 if before is not None else None, previous_M=before, crossing_M=at_crossing,
                qualities=grid, status=status, max_M=float(curve.max()), max_M_Q=99-int(curve.argmax()),
                M_Q8=float(curve[91]),
            ))
    return table


def write_csv(path, records):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def plot(curves, table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(10.7, 9.0), sharex=True, layout='constrained')
    for ax, (detector, curve) in zip(axes.flat, curves.items()):
        ax.plot(QUALITY_AXIS, 100*curve, lw=2, color='#20556e', label='Mean absolute shift')
        ax.axvspan(1, 7.5, color='#e1e6e8', alpha=.55, label='Q below 8')
        for d, color in zip(CFG['candidate_d'], ('#b66117', '#873052')):
            ax.axhline(100*d, lw=1, ls='--', color=color, label=f'd = {d:.2f}')
            row = next(item for item in table if item['detector'] == detector and item['d'] == d)
            if row['Q_star'] is not None:
                ax.scatter(row['Q_star'], 100*row['crossing_M'], color=color, s=29, zorder=3)
                ax.annotate(f"Q{row['Q_star']}", (row['Q_star'], 100*row['crossing_M']),
                            xytext=(-5, 8 if d == .15 else -12), textcoords='offset points',
                            ha='right', color=color, fontsize=9)
        ax.set(title=DET_NAMES[detector], xlim=(99, 1), ylim=(0, 108*max(curve.max(), max(CFG['candidate_d']))))
        ax.set_xticks([99, 80, 60, 40, 20, 8, 1])
        ax.tick_params(labelbottom=True)
        ax.grid(axis='y', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].axis('off')
    axes[-1, -1].legend(handles, labels, loc='center left', frameon=False)
    fig.suptitle('JPEG quality and original-head probability shift', fontsize=16, fontweight='bold')
    fig.supxlabel('JPEG quality Q (scanned from 99 to 1)')
    fig.supylabel('Mean absolute change in fake probability (percentage points)')
    fig.savefig(ROOT/'curves.png', dpi=160)
    plt.close(fig)


def main():
    lock()
    started = time.monotonic()
    prior_failure = ROOT/'failure.json'
    if prior_failure.exists():
        prior_failure.replace(ROOT/f'failed_attempt_{time.time_ns()}.json')
    dump(ROOT/'status.json', dict(stage='AUDITING_R29_AND_MEASURING_CURVES', UTC=utc()))
    curves, sample, provenance = measurements()
    table = selection(curves)
    write_csv(ROOT/'sample_manifest.csv', sample)
    write_csv(ROOT/'curves.csv', [
        dict(detector=detector, quality=int(q), M=float(m))
        for detector, curve in curves.items() for q, m in zip(QUALITY_AXIS, curve)
    ])
    write_csv(ROOT/'quality_selection.csv', table)
    coverage = [
        dict(d=d, eligible_detectors=sum(row['d'] == d and row['status'] == 'eligible' for row in table),
             invalid=[row['detector'] for row in table if row['d'] == d and row['status'] != 'eligible'])
        for d in CFG['candidate_d']
    ]
    eligible = [row['d'] for row in coverage if not row['invalid']]
    dump(ROOT/'selection.json', dict(
        sample_count=200, real=100, fake=100, content_groups=100, excluded=0, original_view='aligned',
        reused_images_and_qualities=200*100*len(DET_NAMES), new_detector_forwards=0,
        comparison='M(Q) > d', probability_definition='sigmoid(fake-oriented original-head logit)',
        table=table, coverage=coverage, eligible_common_d=eligible, provenance=provenance,
    ))
    plot(curves, table)
    state = dict(stage='AWAITING_DEVELOPMENT_TRAINING' if eligible else 'STOPPED_NO_ELIGIBLE_COMMON_D',
                 UTC=utc(), eligible_common_d=eligible, coverage=coverage, training_started=False,
                 external_evaluation_started=False, seconds=time.monotonic()-started)
    if not eligible:
        files = ('sample_manifest.csv', 'curves.csv', 'quality_selection.csv', 'selection.json', 'curves.png')
        dump(ROOT/'completion.json', dict(**state, files={name: sha(ROOT/name) for name in files}))
    dump(ROOT/'status.json', state)
    print(state, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        dump(ROOT/'failure.json', dict(UTC=utc(), type=type(error).__name__, message=str(error)))
        raise
