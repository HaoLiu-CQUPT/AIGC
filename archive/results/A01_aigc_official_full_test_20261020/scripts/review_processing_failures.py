"""Review processing failures without changing images, models or TEST choices."""
from common import *
import numpy as np


def main():
    assert not (ROOT/'preperformance_lock.json').exists()
    assert not any((ROOT/'predictions').glob('*/summary.json'))
    data=records();refs=[json.loads(x) for x in (ROOT/'reference_manifest.jsonl').open()]
    assert len(data)==len(refs)
    assert [r['id'] for r in data]==[r['id'] for r in refs]
    image_lock=json.loads((ROOT/'image_lock.json').read_text())
    for name,expected in image_lock['image_code_sha256'].items():
        assert sha(ROOT/name)==expected,'Frozen image implementation changed: '+name
    failures=[];reference_ok=np.array([bool(r.get('reference_ok')) for r in refs])
    for r,ref in zip(data,refs):
        if ref.get('reference_ok'):continue
        error=ref.get('failure','')
        if r['decode_ok']:
            if error.startswith('SystemInterruption:'):
                recovery=json.loads((ROOT/'reference_recovery_audit.json').read_text())
                known={x['id']:x['failure'] for x in recovery['interrupted_attempts']}
                assert recovery['test_performance_computed']==False and known.get(r['id'])==error
                stage='VAE_SYSTEM_INTERRUPTION'
            else:
                assert error.startswith('OutOfMemoryError: CUDA out of memory.'),('Unreviewed reference failure',r['id'],error)
                stage='VAE_GPU_OOM'
        else:
            assert error==r['failure'],('Source failure changed',r['id'],error)
            stage='source_decode'
        failures.append(dict(id=r['id'],index=r['index'],generator=r['generator'],label=r['label'],zip_path=r['zip_path'],
            stage=stage,detector='',branch='R21' if r['decode_ok'] else 'source',failure=error,
            aligned_width=r.get('aligned_width'),aligned_height=r.get('aligned_height')))
    attempts=[json.loads(x) for x in (ROOT/'vae_attempts.jsonl').open()]
    expected={r['id'] for r in data if r['decode_ok']}
    assert len(attempts)==len(expected) and {x['id'] for x in attempts}==expected
    assert len({x['id'] for x in attempts})==len(attempts),'Successful or failed VAE inputs were retried'
    coverage=[];masks={}
    for det in DETECTORS:
        folder=ROOT/'features'/det
        summary=json.loads((folder/'summary.json').read_text());assert summary['status']=='COMPLETE'
        z=np.load(folder/'raw_logits.npy',mmap_mode='r');mask=np.load(folder/'main_valid.npy')
        assert np.array_equal(mask,np.isfinite(z).all(1)) and not np.any(mask&~reference_ok)
        masks[det]=mask
        for line in (folder/'input_manifest.jsonl').open():
            item=json.loads(line)
            if 'error' not in item:continue
            r=data[item['position']//4];branch=item['branch'];error=item['error']
            explained=((not r['decode_ok']) or (branch=='R21' and not reference_ok[r['index']]))
            if not explained:
                assert error.startswith('OutOfMemoryError: CUDA out of memory.') or error=='equivalent_forward_failed',('Unreviewed native error',det,item)
            failures.append(dict(id=r['id'],index=r['index'],generator=r['generator'],label=r['label'],zip_path=r['zip_path'],
                stage='native_input_or_forward',detector=det,branch=branch,failure=error,
                aligned_width=r.get('aligned_width'),aligned_height=r.get('aligned_height')))
        for gen in sorted({r['generator'] for r in data}):
            indices=np.array([r['index'] for r in data if r['generator']==gen]);labels=np.array([data[i]['label'] for i in indices])
            valid=mask[indices]
            coverage.append(dict(detector=det,generator=gen,official_real=int((labels==0).sum()),official_fake=int((labels==1).sum()),
                effective_real=int(((labels==0)&valid).sum()),effective_fake=int(((labels==1)&valid).sum()),
                missing_real=int(((labels==0)&~valid).sum()),missing_fake=int(((labels==1)&~valid).sum())))
    csvwrite(ROOT/'processing_failures.csv',failures);csvwrite(ROOT/'coverage_by_generator.csv',coverage)
    dump(ROOT/'processing_failure_review.json',dict(status='REVIEWED_BEFORE_TEST_PERFORMANCE',
        reviewed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),test_performance_computed=False,
        N=len(data),valid_source=len(expected),VAE_attempts=len(attempts),VAE_success=int(reference_ok.sum()),
        missing_reference_ids=[r['id'] for r,ok in zip(data,reference_ok) if not ok],
        main_valid={d:int(m.sum()) for d,m in masks.items()},
        complete_official_archive_audited=True,full_valid_source_coverage=all(int(m.sum())==len(expected) for m in masks.values()),
        policy='Keep every processing failure and original bytes; no retry, resizing, tiling, precision, model, scaler, seed or threshold change. All methods in each detector use the predeclared finite-branch intersection; native baselines additionally retain all available legal source inputs. Missing scope is explicit, never describe effective subsets as complete TEST performance.',
        performance_independent=True,failure_manifest_sha256=sha(ROOT/'processing_failures.csv'),coverage_sha256=sha(ROOT/'coverage_by_generator.csv')))
    print('PROCESSING_FAILURES_REVIEWED',len(failures),{d:int(m.sum()) for d,m in masks.items()},flush=True)


if __name__=='__main__':main()
