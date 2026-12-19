import fcntl
import importlib.util
import os
import time
import traceback

from r07_common import CFG, ROOT, dump, lock, metadata, sha, utc, verified
from shared import METHOD, R21
from prepare import lock_for

import numpy as np

spec = importlib.util.spec_from_file_location('r21_pipeline', R21/'scripts'/'pipeline.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
launch, run_group, state, task = runner.launch, runner.run_group, runner.state, runner.task


def wait_for_pilot():
    from pathlib import Path
    import shutil
    from shared import sigmoid
    from pilot import summarize
    from crossing import first_crossing, qualities
    state('VERIFY_R29_CURVES')
    source = Path(CFG['r29'])
    old = metadata(source/'selection_freeze.json')['selection']
    for file, digest in metadata(source/'code_lock.json')['files'].items():
        if file in ['scripts/'+name+'.py' for name in ('r07_common','crossing','shared','prepare','pilot','train','evaluate')]:
            verified(ROOT/file,digest)
    selection = {}
    shared_ids = None
    for det,d in CFG['detector_d'].items():
        base=source/'pilot'/det
        prev=metadata(verified(base/'result.json',old[det]['sha256']))
        archive=verified(base/'curves.npz',prev['curves_sha256'])
        target=ROOT/'pilot'/det
        target.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(archive,target/'curves.npz')
        with np.load(archive,allow_pickle=False) as data:
            ids,fit,y=data['index'],data['fit'],data['label']
            if shared_ids is None: shared_ids=ids
            assert np.array_equal(ids,shared_ids) and np.array_equal(y,np.tile([0,1],100))
            assert np.array_equal(fit,np.arange(200)<CFG['fit_images'])
            assert set(prev['fit_groups']).isdisjoint(prev['audit_groups'])
            delta=np.abs(sigmoid(data['logits_q99_to_q1'])-sigmoid(data['original_logit'][:,None]))
            curve=delta[fit].mean(axis=0)
            np.testing.assert_array_equal(curve,data['mean_fit_difference'])
            q=int(first_crossing(curve,d))
            assert q==CFG['expected_q'][det] and q>=8 and d>prev['d']
            grid=qualities(q).tolist()
            dump(target/'result.json',dict(status='COMPLETE',detector=det,d=d,initial_quality=q,
                 qualities=grid,search_anchors=CFG['search_anchors'],fixed_start_fallback=False,
                 fit=summarize(delta[fit],y[fit],d),audit=summarize(delta[~fit],y[~fit],d),
                 source_R29_sha256=old[det]['sha256'],prior_d=prev['d'],
                 **{k:prev[k] for k in ('fit_groups','audit_groups','manifest_sha256','curves_sha256')}))
            _,signature=lock_for(det)
            selection[det]=dict(d=d,q=q,qualities=grid,sha256=signature)
            print(det,d,grid,flush=True)
    assert set(selection)==set(CFG['detectors'])
    dump(ROOT/'selection_freeze.json',dict(status='FROZEN',UTC=utc(),selection=selection))


def freeze_models():
    catalog = []
    selection = metadata(ROOT/'selection_freeze.json')['selection']
    for detector in CFG['detectors']:
        for seed in CFG['seeds']:
            relative = ROOT/'tasks'/detector/f'{METHOD}_seed{seed}'
            result = metadata(relative/'result.json')
            assert result['status'] == 'COMPLETE' and result['selection_sha256'] == selection[detector]['sha256']
            assert (result['train_images'], result['val_images']) == (50000, 5000)
            for name, digest in result['files'].items():
                verified(relative/name, digest)
            catalog.append(dict(result, task=relative.relative_to(ROOT).as_posix()))
    dump(ROOT/'model_catalog.json', catalog)
    dump(ROOT/'development_freeze.json', dict(status='FROZEN', UTC=utc(), trained_tasks=len(catalog),
                                              catalog_sha256=sha(ROOT/'model_catalog.json'),
                                              selection_sha256=sha(ROOT/'selection_freeze.json')))


def report(marker, *args):
    if not (ROOT/marker).exists():
        state('DEVELOPMENT_REPORT' if args else 'REPORT')
        process = launch(task('development_report' if args else 'report', 'report.py', list(args), marker))
        assert process.wait() == 0 and (ROOT/marker).exists()


def main():
    lock()
    with (ROOT/'pipeline.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dump(ROOT/'launch.json', dict(pid=os.getpid(), UTC=utc(), code_lock_sha256=sha(ROOT/'code_lock.json')))
        try:
            if not (ROOT/'selection_freeze.json').is_file():
                wait_for_pilot()
            training = [task(f'train_{d}', 'train.py', [d], f'training_summary_{d}_{METHOD}.json')
                        for d in CFG['detectors']]
            run_group('DEVELOPMENT', training)
            if not (ROOT/'development_freeze.json').is_file():
                freeze_models()
            report('development_completion.json', '--development')
            state('DEVELOPMENT_COMPLETE')
        except Exception:
            failure = traceback.format_exc()
            dump(ROOT/'failure.json', dict(UTC=utc(), traceback=failure))
            state('FAILED', traceback=failure)
            raise


if __name__ == '__main__':
    main()
