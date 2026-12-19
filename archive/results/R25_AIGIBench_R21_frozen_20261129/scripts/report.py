"""Build the screenshot-format tables and same-sample evaluation details."""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from audit import ROOT, dump, metadata, sha, write_rows
from score import ALIGNED, CFG, NATIVE, OLD, RUN, SEEDS, VARIANTS, check_run, load_records, save_npz, token, verified
from statistics_r21 import COUNTS, RATES, cells
from table_style import CARD_HEIGHT, DETECTORS, METHODS, METRICS, SCALE, WIDTH, blank, label, table


def collect(folder, records):
    parts = sorted(folder.glob('shard_*.json'))
    start = 0
    results, exclusions = {}, []
    for part in parts:
        receipt = metadata(part)
        assert receipt['manifest_sha256'] == metadata(ROOT/'sample_lock.json')['manifest_sha256']
        assert receipt['start']==start and receipt['end']==min(start+RUN['shard_rows'], len(records))
        with np.load(verified(part.with_suffix('.npz'), receipt['sha256'])) as payload:
            if len(payload['index']):
                for key in payload.files:
                    results.setdefault(key, []).append(payload[key].copy())
        start = receipt['end']
        exclusions.extend(receipt['failures'])
    assert start==len(records)
    data = {k:np.concatenate(v) for k,v in results.items()}
    assert np.array_equal(data['index'], np.setdiff1d(np.arange(len(records)), [r['index'] for r in exclusions]))
    return data, exclusions


def render(means, count):
    picked = means[means.group.eq('MACRO')].set_index(['detector', 'method'], verify_integrity=True)
    top, step = 83, CARD_HEIGHT+8
    sheet = blank(WIDTH, top+len(DETECTORS)*step)
    canvas = ImageDraw.Draw(sheet)
    label(canvas, 22, 26, 'AIGIBench', 29, bold=True)
    label(canvas, 22, 57, f'官方测试 · {count:,} 张 · 25 个子集宏平均 · 红色为该列最高值',
          17, color='#50647a')
    folder = ROOT/'tables'
    folder.mkdir(exist_ok=True)
    for position, (detector, display) in enumerate(DETECTORS):
        scores = [tuple(float(picked.loc[(detector, method), key]) for key in METRICS) for method, _ in METHODS]
        table('AIGIBench', display, scores, standalone=True).save(folder/f'aigibench_{detector}.png', optimize=True)
        sheet.paste(table('AIGIBench', display, scores, standalone=False), (0, (top+position*step)*SCALE))
    sheet.save(folder/'aigibench_overview.png', optimize=True)


def main():
    check_run()
    records = load_records()
    results = {}
    exclusions = []
    for name in (*CFG['detectors'], 'R05'):
        results[name], failed = collect(ROOT/'evaluation'/name, records)
        exclusions.extend(dict(row, stage=name) for row in failed)
    ids = np.setdiff1d(np.arange(len(records)), [r['index'] for r in exclusions])
    y = np.array([records[i]['label'] for i in ids], dtype='int64')
    groups = np.array([records[i]['generator'] for i in ids])
    assert len({(g, label) for g,label in zip(groups,y)})==50
    metrics, deltas = [], []
    for detector in CFG['detectors']:
        result = results[detector]
        old = results['R05']
        lookup = np.searchsorted(result['index'], ids)
        old_lookup = np.searchsorted(old['index'], ids)
        assert np.array_equal(result['index'][lookup], ids) and np.array_equal(old['index'][old_lookup], ids)
        payload = {name:values[lookup] for name, values in result.items() if name!='index'}
        for seed in SEEDS:
            name = 'score_'+token(OLD, seed)
            payload[name] = old[f'{detector}_{name}'][old_lookup]
        save_npz(ROOT/'evaluation'/detector/'paired_scores_choices.npz', dict(index=ids,label=y,**payload))
        table_by_model = {}
        expected = [(NATIVE,0), (ALIGNED,0), *((method,seed) for method in (*VARIANTS,OLD) for seed in SEEDS)]
        for method, seed in expected:
            table_by_model[method, seed] = cells(y, payload['score_'+token(method,seed)], groups)
            for group, values in table_by_model[method, seed].items():
                metrics.append(dict(detector=detector, method=method, seed=seed, group=group,
                                    threshold_logit=0, **values))
        for method in VARIANTS:
            for seed in SEEDS:
                references = [(NATIVE,0), (ALIGNED,0), (OLD,seed)]
                if method=='feature_first':
                    references.append(('fixed',seed))
                for other, ref_seed in references:
                    for group, left in table_by_model[method,seed].items():
                        right = table_by_model[other,ref_seed][group]
                        delta = {f'delta_{key}': left[key]-right[key] if left[key] is not None else None
                                 for key in (*COUNTS,*RATES)}
                        deltas.append(dict(detector=detector, method=method, seed=seed, reference=other,
                                           reference_seed=ref_seed, group=group, **delta))
    frame = pd.DataFrame(metrics)
    comparisons = pd.DataFrame(deltas)
    for key in COUNTS:
        frame[key] = frame[key].astype('Int64')
        comparisons['delta_'+key] = comparisons['delta_'+key].astype('Int64')
    frame.to_csv(ROOT/'per_seed_group_metrics.csv', index=False)
    comparisons.to_csv(ROOT/'per_seed_paired_differences.csv', index=False)
    means = frame.groupby(['detector','method','group'],sort=False)[list(RATES)].agg(['mean','std'])
    means.columns = [rate if function=='mean' else rate+'_seed_std' for rate,function in means.columns]
    means = means.reset_index()
    means.to_csv(ROOT/'seed_mean_metrics.csv', index=False)
    delta_means = comparisons.groupby(['detector','method','reference','group'],sort=False)[
        ['delta_'+key for key in RATES]].mean()
    delta_means.to_csv(ROOT/'seed_mean_paired_differences.csv')
    write_rows(ROOT/'inference_exclusions.jsonl', exclusions)
    source = ROOT.parent/'R21_adaptive_jpeg8_20261124'
    receipt = metadata(source/'completion.json')
    for filename in ('historical_r05_dev_fpr5.csv','training_details.csv','epoch_metrics.csv'):
        frame = pd.read_csv(verified(source/filename, receipt['files'][filename]))
        if filename=='epoch_metrics.csv':
            frame = frame[frame.method.isin(VARIANTS)]
        elif filename=='training_details.csv':
            frame = frame[frame.variant.isin(VARIANTS)]
        name = filename if filename.startswith('historical') else 'reused_R21_'+filename
        frame.to_csv(ROOT/name,index=False)
    render(means, len(ids))
    audit = metadata(ROOT/'audit_summary.json')
    names = ['per_seed_group_metrics.csv', 'per_seed_paired_differences.csv', 'seed_mean_metrics.csv',
             'seed_mean_paired_differences.csv', 'inference_exclusions.jsonl',
             'historical_r05_dev_fpr5.csv', 'reused_R21_training_details.csv', 'reused_R21_epoch_metrics.csv',
             'tables/aigibench_overview.png']
    dump(ROOT/'completion.json', dict(status='COMPLETE', official_rows=audit['official_rows'],
         rows_after_audit=len(records), paired_rows=len(ids), paired_real=int((y==0).sum()), paired_fake=int((y==1).sum()),
         inference_excluded=len(records)-len(ids), groups=25, detectors=list(CFG['detectors']),
         files={name:sha(ROOT/name) for name in names}))


if __name__=='__main__':
    main()
