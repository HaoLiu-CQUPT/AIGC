"""Resume the frozen reference implementation without repeating a VAE attempt.

The host reboot interrupted three journalled calls before a complete PNG plus
sidecar was committed. Preserve these as failures, never call them again.
"""
from common import *
import fcntl
import references as frozen

ERROR = 'SystemInterruption: host reboot before committed VAE PNG and sidecar; journalled attempt retained, no retry'


def main():
    lock=(ROOT/'reference_recovery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'preperformance_lock.json').exists()
    assert not (ROOT/'reference_summary.json').exists()
    assert not any((ROOT/'predictions').glob('*/summary.json'))
    for name,expected in json.loads((ROOT/'image_lock.json').read_text())['image_code_sha256'].items():
        assert sha(ROOT/name)==expected
    old_pid=int((ROOT/'references.pid').read_text())
    assert not (Path('/proc')/str(old_pid)).exists(), 'Original reference process must have ended'
    rows=records();byid={r['id']:r for r in rows}
    attempts=[json.loads(x) for x in (ROOT/'vae_attempts.jsonl').open()]
    attempted={r['id'] for r in attempts}
    assert len(attempted)==len(attempts)
    for a in attempts:
        r=byid[a['id']]
        assert r['decode_ok'] and a['seed']==r['vae_seed'] and a['source_sha256']==r['file_sha256']
    committed=[json.loads(x) for p in sorted((ROOT/'reference_shards').glob('*.jsonl')) for x in p.open()]
    assert [r['id'] for r in committed]==[r['id'] for r in rows[:len(committed)]]
    committed_ids={r['id'] for r in committed}
    uncommitted=[];reusable=[]
    for a in attempts:
        if a['id'] in committed_ids:continue
        side=ROOT/'references/R21'/a['id'][4:6]/(a['id']+'.json')
        if side.exists():
            c=json.loads(side.read_text())
            assert c['reference_ok'] and c['file_sha256']==a['source_sha256'] and c['vae_seed']==a['seed']
            assert sha(c['R21_path'])==c['R21_sha256']
            reusable.append(dict(id=a['id'],sidecar_sha256=sha(side),R21_sha256=c['R21_sha256']))
        else:
            png=side.with_suffix('.png');tmp=side.with_suffix('.tmp')
            uncommitted.append(dict(**a,zip_path=byid[a['id']]['zip_path'],failure=ERROR,
                orphan_files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in [png,tmp] if p.exists()]))
    # Evidence was inspected before writing this recovery; stop on any discrepancy.
    assert len(committed)==138240 and len(attempts)==138632 and len(reusable)==390
    expected={
        'A01_606d21b3be0b5754cf56112a475911487714bc46ddb8e2fe29669105833ec860',
        'A01_abf89c705987ea82e6a120c5870b3f8b99d979036e3d6eb8923b5a0769c4322f',
        'A01_36e851105437d71ec6f7626919f76e032edd202c83a18c5b200061a04cab26ac'}
    assert {r['id'] for r in uncommitted}==expected
    recovery=dict(status='REVIEWED_BEFORE_TEST_PERFORMANCE',test_performance_computed=False,
        reviewed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        committed_rows=len(committed),attempts_before=len(attempts),
        attempt_ledger_sha256_before=sha(ROOT/'vae_attempts.jsonl'),
        reusable_uncommitted_sidecars=reusable,interrupted_attempts=uncommitted,
        policy='Use unchanged frozen references.main; only unattempted IDs may reach VAE. Three journalled calls without committed output become explicit failures. No re-encoding JPEG pairs or repeating successful/failed VAE calls. No changes to image math, models, seeds, precision or thresholds.',
        prior_progress=json.loads((ROOT/'reference_progress.json').read_text()),
        full_lifecycle_peak_available=False)
    dump(ROOT/'reference_recovery_audit.json',recovery)
    dump(ROOT/'reference_progress_before_interruption.json',recovery['prior_progress'])
    original=frozen.InputImages
    class GuardedInputImages(original):
        def __getitem__(self,index):
            row=self.rows[index]
            if row['id'] in expected:return index,None,ERROR
            assert row['id'] not in attempted, 'A previously journalled VAE call would be repeated'
            return super().__getitem__(index)
    frozen.InputImages=GuardedInputImages
    # DataLoader uses fork on this Linux server, so this local class is inherited.
    frozen.main()
    summary=json.loads((ROOT/'reference_summary.json').read_text())
    summary['resource_recovery']='reference_recovery_audit.json'
    summary['timing_and_peak_scope']='Final continuation process only; prior progress retained. Full lifecycle wall time and exact original GPU peak unavailable after host reboot.'
    summary['interrupted_uncommitted_attempts']=len(uncommitted)
    dump(ROOT/'reference_summary.json',summary)
    print('REFERENCE_RECOVERY_FINISHED_NO_VAE_RETRIES',flush=True)


if __name__=='__main__':main()
