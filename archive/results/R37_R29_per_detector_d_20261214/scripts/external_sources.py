"""The six historical paired scopes and their frozen comparison scores."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np

from r07_common import CFG, ROOT, metadata, verified


def load(upstream, script, module_name):
    relative = f'scripts/{script}.py'
    path = verified(upstream/relative, metadata(upstream/'code_lock.json')['files'][relative])
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


R21 = Path(CFG['r21'])
R29 = Path(CFG['r29'])
R30 = ROOT.with_name('R30_R29_three_external_20261204')
R31 = ROOT.with_name('R31_R29_Synthbuster_Chameleon_20261206')
# R30 imports R29's evaluator, whose absolute prepare import belongs to R29.
load(R29, 'prepare', 'prepare')
sys.path.append(str(R30/'scripts'))
load(R30, 'run_common', 'run_common')
frozen = load(R30, 'frozen', 'frozen')
r30_score = load(R30, 'external_score', 'external_score')
r30_report = load(R30, 'summarize_run', 'summarize_run')
r31_inputs = load(R31, 'inputs', 'r31_inputs')

NATIVE, ALIGNED, OLD, REFS = frozen.NATIVE, frozen.ALIGNED, frozen.OLD, frozen.REFS
score_key = frozen.score_key
HISTORICAL_ADAPTIVE = 'crossing_adaptive_test'
EXPECTED = dict(a01=152581, genimage=99991, aiginow=21912, aigibench=212730, synthbuster=10000, chameleon=26009)
DISPLAY = dict(dda='DDA', univfd='UnivFD', rine4='RINE', fatformer='FatFormer', c2pclip='C2P-CLIP')
DATASETS = dict(a01='AIGCDetectBenchmark', genimage='GenImage', aiginow='AIGI-Now',
                aigibench='AIGIBench', synthbuster='Synthbuster', chameleon='Chameleon')


def select_rows(data, indices, labels):
    positions = np.searchsorted(data['index'], indices)
    assert np.array_equal(data['index'][positions], indices)
    assert np.array_equal(data['label'][positions], labels)
    return positions


@lru_cache(maxsize=1)
def comparison_inputs(dataset, detector):
    """Return matching references, aligned feature cache (if available), and sample manifest."""
    if dataset in ('synthbuster', 'chameleon'):
        records, indices, values, receipt = r31_inputs.reference(dataset, detector)
        return validate(dataset, records, indices, values, receipt, frozen.paths(detector, 'a01')[2], None)
    if dataset == 'a01':
        records, valid, vectors, folder, receipt = frozen.dataset_inputs(detector, dataset)
        indices = np.flatnonzero(valid)
        manifest = metadata(R29/'completion.json')['coverage'][dataset]['detectors'][detector]
        assert manifest['manifest_sha256'] == receipt['manifest_sha256'] and not manifest['exclusions']
        ref_base = R21/'evaluation'/detector/dataset
        ref_info = metadata(ref_base/'summary.json')
        assert ref_info['manifest_sha256'] == receipt['manifest_sha256']
        name = 'scores_and_choices.npz'
        source = verified(ref_base/name, ref_info['files'][name])
    else:
        records, indices, receipt, folder, vectors, _ = frozen.inputs(dataset, detector)
        if dataset != 'aiginow':
            source = frozen.reference_file(dataset, detector)
    labels = np.array([records[i]['label'] for i in indices])
    if dataset == 'aiginow':
        stored, receipts = r30_report.collect(dataset, detector)
        assert all(row['manifest_sha256'] == receipt['manifest_sha256'] and not row['failures'] for row in receipts)
        offsets = select_rows(stored, indices, labels)
        old, old_receipts = r30_report.collect(dataset, 'R05')
        assert all(row['manifest_sha256'] == receipt['manifest_sha256'] and not row['failures'] for row in old_receipts)
        old_offsets = select_rows(old, indices, labels)
        scores = {(method, seed): (old[f'{detector}_{score_key(method, seed)}'][old_offsets] if method == OLD
                                    else stored[score_key(method, seed)][offsets]) for method, seed in REFS}
    else:
        with np.load(source) as saved:
            offsets = select_rows(saved, indices, labels)
            scores = {key:saved[score_key(*key)][offsets] for key in REFS}
    return validate(dataset, records, indices, scores, receipt, folder, vectors)


def validate(dataset, records, indices, scores, receipt, folder, vectors):
    assert len(indices) == EXPECTED[dataset] and np.all(np.diff(indices) > 0)
    assert set(scores) == set(REFS)
    assert all(v.shape == indices.shape and np.isfinite(v).all() for v in scores.values())
    return records, indices, scores, receipt, folder, vectors


def external_lock():
    from r07_common import lock
    lock()
    for name, digest in metadata(ROOT/'external_code_lock.json')['files'].items():
        verified(ROOT/name, digest)


def adaptive_reference(dataset, detector, paired_indices, labels, manifest):
    if dataset=='a01':
        base=R29/'evaluation'/detector/dataset
        receipt=metadata(base/'summary.json')
        assert receipt['manifest_sha256']==manifest
        name='scores_and_choices.npz'
        parts=[verified(base/name,receipt['files'][name])]
    else:
        run = R31 if dataset in ('synthbuster','chameleon') else R30
        parts=[]
        for marker in sorted((run/'evaluation'/dataset/detector).glob('part*/summary.json')):
            receipt=metadata(marker)
            assert receipt['manifest_sha256']==manifest
            parts.append(verified(marker.parent/'scores.npz',receipt['scores_sha256']))
        assert parts and len(parts)==receipt['parts']
    keys=('index','label',*(score_key(HISTORICAL_ADAPTIVE,s) for s in CFG['seeds']))
    payload={key:[] for key in keys}
    for file in parts:
        with np.load(file) as archive:
            for key in keys:
                payload[key].append(archive[key])
    data={key:np.concatenate(arrays) for key,arrays in payload.items()}
    order=data['index'].argsort()
    aligned={key:array[order] for key,array in data.items()}
    use=select_rows(aligned,paired_indices,labels)
    return {(HISTORICAL_ADAPTIVE,s):aligned[score_key(HISTORICAL_ADAPTIVE,s)][use] for s in CFG['seeds']}
