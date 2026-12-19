import pandas as pd

from evaluate import BASE, NATIVE, RATES
from inputs import R15, read, verified
from r07_common import CFG, ROOT, dump, lock, sha


def main():
    lock()
    locked = read(ROOT/'sample_lock.json')
    summaries = {}
    metric, paired = [], []
    for detector in CFG['detectors']:
        out = ROOT/'evaluation'/detector
        result = read(out/'summary.json')
        assert result['models']==41
        summaries[detector] = result
        metric.append(pd.read_csv(verified(out/'metrics.csv',result['files']['metrics.csv'])))
        paired.append(pd.read_csv(verified(out/'paired_differences.csv',result['files']['paired_differences.csv'])))
    frame, delta = pd.concat(metric,ignore_index=True), pd.concat(paired,ignore_index=True)
    scopes = locked['scopes']
    groups = len(read(ROOT/'preflight.json')['generators'])+2
    assert len(frame)==len(CFG['detectors'])*len(scopes)*41*groups
    assert len(delta)==len(CFG['detectors'])*len(scopes)*75*groups
    if locked['residual_prompt_exclusions']==0:
        old_file = 'per_seed_generator_metrics.csv'
        old = pd.read_csv(verified(R15/old_file,read(R15/'completion.json')['files'][old_file]))
        keys = ['scope','detector','method','group']
        names = [NATIVE,'native_aligned']
        check = frame[frame.method.isin(names)].merge(old[old.method.isin(names)],on=keys,validate='1:1')
        assert len(check)==len(frame[frame.method.isin(names)])
        for m in RATES:
            assert (check[f'{m}_x']-check[f'{m}_y']).abs().max()<1e-12, m
    keys = ['dataset','scope','detector','method','group']
    rate_delta = [f'delta_{m}' for m in RATES]
    mean = frame.groupby(keys)[RATES].mean().reset_index()
    mean_delta = delta.groupby([*keys,'reference'])[rate_delta].mean().reset_index()
    macro = mean[(mean.group=='MACRO') & (mean.scope==CFG['primary_scope']) & (mean.method!='native_aligned')]
    assert len(macro)==len(CFG['detectors'])*(2+len(CFG['variants']))
    files = {
        'per_seed_generator_metrics.csv':frame,
        'per_seed_paired_differences.csv':delta,
        'summary_seed_mean.csv':mean,
        'paired_seed_mean.csv':mean_delta,
        'presentation_macro.csv':macro,
    }
    for name, table in files.items():
        table.to_csv(ROOT/name,index=False)
    digests = {name:sha(ROOT/name) for name in [*files,'reused_training.json','model_catalog.json',
                                               'sample_lock.json','processing_exclusions.json']}
    dump(ROOT/'completion.json',dict(status='COMPLETE',scopes=scopes,
                                    detectors=list(CFG['detectors']),references=[NATIVE,BASE],
                                    threshold_logit=0,scaler='r16',trained_tasks=0,reused_models=195,
                                    sample_exclusions=locked['residual_prompt_exclusions'],files=digests))


if __name__=='__main__':
    main()
