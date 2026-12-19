"""Start the six locked tests only after all 15 R37 models freeze."""

import fcntl
from pathlib import Path
import sys
import time
import traceback

from r07_common import CFG, ROOT, dump, metadata, utc, sha
from pipeline import runner
from external_sources import DATASETS, DISPLAY, EXPECTED, comparison_inputs, external_lock


def state(stage,**fields):
    dump(ROOT/'external_status.json',dict(stage=stage,UTC=utc(),gpu_pool=CFG['gpu_pool'],**fields))


def run_report(dataset):
    marker='completion.json' if dataset=='all' else f'reports/{dataset}/completion.json'
    if (ROOT/marker).exists():
        return
    state('AGGREGATING',dataset=dataset)
    process=runner.launch(runner.task(f'external_report_{dataset}','external_report.py',[dataset],marker))
    assert process.wait()==0 and (ROOT/marker).exists(),dataset


def main():
    external_lock()
    with (ROOT/'external_pipeline.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import external_report, external_adaptive
            while not (ROOT/'development_completion.json').exists():
                status=metadata(ROOT/'status.json')['stage']
                assert status!='FAILED' and not (ROOT/'failure.json').exists()
                assert (Path('/proc')/str(metadata(ROOT/'launch.json')['pid'])/'cmdline').exists() or (ROOT/'development_completion.json').exists()
                state('WAITING_FOR_DEVELOPMENT_FREEZE',development=status)
                time.sleep(30)
            freeze=ROOT/'development_freeze.json'
            assert metadata(freeze)['status']=='FROZEN'
            assert metadata(freeze)['trained_tasks']==15
            assert metadata(ROOT/'development_completion.json')['status']=='DEVELOPMENT_COMPLETE'
            external_lock()
            runner.state=state
            weighting=dict(dda=2.5,fatformer=2.5,univfd=1,rine4=1,c2pclip=1)
            pairs=sorted(((ds,d) for ds in DATASETS for d in DISPLAY),
                         key=lambda job:EXPECTED[job[0]]*weighting[job[1]],reverse=True)
            jobs=[runner.task(f'adaptive_{ds}_{d}','external_adaptive.py',[ds,d],
                              f'evaluation/{ds}/{d}/summary.json') for ds,d in pairs]
            runner.run_group('SCORING',jobs)
            for dataset in DATASETS:
                run_report(dataset)
            run_report('all')
            state('COMPLETE',development_freeze_sha256=sha(freeze))
        except Exception:
            failure=traceback.format_exc()
            dump(ROOT/'external_failure.json',dict(UTC=utc(),traceback=failure))
            state('FAILED',traceback=failure)
            raise


if __name__=='__main__':
    if sys.argv[1:]==['--check-sources']:
        external_lock()
        for dataset in DATASETS:
            _,indices,values,receipt,_,_=comparison_inputs(dataset,'c2pclip')
            print(dataset,len(indices),len(values),receipt['manifest_sha256'],flush=True)
    else:
        main()
