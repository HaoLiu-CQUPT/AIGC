"""Same A01: verify cached native outputs, finish four workers sequentially."""
from common import *
import subprocess
from run_remaining import launch


def main():
    original=int((ROOT/'pipeline_original.pid').read_text())
    assert not (Path('/proc')/str(original)).exists(),'Original driver must have exited'
    assert (ROOT/'reference_summary.json').exists()
    assert not (ROOT/'preperformance_lock.json').exists()
    state=json.loads((ROOT/'resource_paused_workers.json').read_text())
    assert state.get('interrupted_for_memory') and not state.get('resumed')
    phases={}
    for det in DETECTORS:
        if (ROOT/'features'/det/'summary.json').exists():
            phases[det]={'completed_without_restart':True,'summary_sha256':sha(ROOT/'features'/det/'summary.json')}
            continue
        assert det in state['groups'],('Missing resource checkpoint',det)
        for pid in state['groups'][det]:
            path=Path('/proc')/str(pid)
            if path.exists():
                value=(path/'stat').read_text();status=value[value.rfind(')')+2:].split()[0]
                assert status=='Z',('Old worker still active',det,pid,status)
        folder=ROOT/'features'/det
        assert not (folder/'summary.json').exists()
        before=sum(json.loads(line)['single_image_forwards'] for line in (folder/'forward_ledger.jsonl').open())
        started=time.time()
        # features.py verifies every committed row's h SHA and raw logit, skips
        # finished shards, retains the complete previous native-call ledger.
        process=launch('features.py',[det],'features_'+det)
        assert process.wait()==0,'Native cache restart failed: '+det
        summary=json.loads((folder/'summary.json').read_text())
        assert summary['status']=='COMPLETE' and summary['native_forwards']<=summary['budget']
        phases[det]={'native_attempts_before_restart':before,'native_attempts_total':summary['native_forwards'],
            'additional_native_attempts':summary['native_forwards']-before,'restart_wall_seconds':time.time()-started,
            'committed_cache_hash_verification_required_by_unchanged_features_code':True,
            'summary_sha256':sha(folder/'summary.json'),
            'first_segment_progress_sha256':sha(folder/'progress_before_memory_interrupt.json'),
            'first_segment_torch_peak_unavailable':True}
        dump(ROOT/'resource_restart_summary.json',phases)
        print('NATIVE_CACHE_RESTART_COMPLETED',det,phases[det],flush=True)
    state.update(resumed=True,resumption='same frozen code restarted sequentially from individually verified committed cache',
        resumed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    dump(ROOT/'resource_paused_workers.json',state)
    with (ROOT/'resource_flow_control.jsonl').open('a') as handle:
        handle.write(json.dumps({'utc':state['resumed_utc'],'action':'All four native workers completed after sequential verified-cache restart',
            'resumed':True,'summary_sha256':sha(ROOT/'resource_restart_summary.json'),'all_fixed_model_and_image_contracts_unchanged':True})+'\n')
    from resume_after_failure_review import main as remaining
    remaining()


if __name__=='__main__':main()
