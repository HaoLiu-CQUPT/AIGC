import pandas as pd

from evaluate import BASE, COUNTS, NATIVE, RATES
from inputs import read, verified
from r07_common import CFG, ROOT, dump, lock, sha


def main():
    lock()
    locked = read(ROOT/'sample_lock.json')
    metric, paired = [], []
    for detector in CFG['detectors']:
        out = ROOT/'evaluation'/detector
        result = read(out/'summary.json')
        assert result['models']==41
        metric.append(pd.read_csv(verified(out/'metrics.csv',result['files']['metrics.csv'])))
        paired.append(pd.read_csv(verified(out/'paired_differences.csv',result['files']['paired_differences.csv'])))
    frame, delta = pd.concat(metric,ignore_index=True), pd.concat(paired,ignore_index=True)
    scopes = locked['scopes']
    assert len(frame)==len(CFG['detectors'])*len(scopes)*41
    assert len(delta)==len(CFG['detectors'])*len(scopes)*75
    for scope, meta in scopes.items():
        sub = frame[frame.scope==scope]
        assert (sub.N==meta['rows']).all() and (sub.real_n==meta['real']).all() and (sub.fake_n==meta['fake']).all()
        assert ((sub.TN+sub.FP)==sub.real_n).all() and ((sub.FN+sub.TP)==sub.fake_n).all()
    for key in COUNTS:
        frame[key] = frame[key].astype('Int64')
        delta['delta_'+key] = delta['delta_'+key].astype('Int64')
    keys = ['dataset','scope','detector','method','group']
    rate_delta = [f'delta_{m}' for m in RATES]
    mean = frame.groupby(keys)[RATES].mean().reset_index()
    mean_delta = delta.groupby([*keys,'reference'])[rate_delta].mean().reset_index()
    main = mean[(mean.scope==CFG['primary_scope']) & (mean.method!='native_aligned')]
    assert len(main)==len(CFG['detectors'])*(2+len(CFG['variants']))
    files = {
        'per_seed_generator_metrics.csv':frame,
        'per_seed_paired_differences.csv':delta,
        'summary_seed_mean.csv':mean,
        'paired_seed_mean.csv':mean_delta,
        'presentation_all.csv':main,
    }
    for name, table in files.items():
        table.to_csv(ROOT/name,index=False)
    digests = {name:sha(ROOT/name) for name in [*files,'reused_training.json','model_catalog.json',
                                               'sample_lock.json','processing_exclusions.json','audit_lock.json',
                                               'input_exclusions.jsonl','overlap_relations.jsonl']}
    dump(ROOT/'completion.json',dict(status='COMPLETE',scopes=scopes,
                                    detectors=list(CFG['detectors']),references=[NATIVE,BASE],
                                    threshold_logit=0,scaler='r16',trained_tasks=0,reused_models=195,
                                    sample_exclusions=locked['processing_exclusions'],files=digests))


if __name__=='__main__':
    main()
