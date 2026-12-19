import argparse

from evaluate import (ALIGNED, NATIVE, OLD, R21, ROOT, RUN, SCOPE, SEEDS, VARIANTS, dump,
                      legacy_scores, metadata, sample, save_npz, sha, token, verified, verify_code)
from statistics_r21 import COUNTS, RATES, classify_metrics
from table_style import CARD_HEIGHT, MUTED, SCALE, WIDTH, blank, label, table

import numpy as np
import pandas as pd
from PIL import ImageDraw


def aggregate(folder, ids, manifest, summaries):
    assert sum(summary['rows'] for summary in summaries)==len(ids)
    assert all(summary['status']=='COMPLETE' and summary['manifest_sha256']==manifest for summary in summaries)
    files = sorted(folder.glob('shard_*.json'))
    assert len(files)==sum(summary['shards'] for summary in summaries)
    blocks, failures, covered = [], [], []
    for receipt_path in files:
        receipt = metadata(receipt_path)
        assert receipt['manifest_sha256']==manifest
        covered.extend(receipt['indices'])
        failures.extend(receipt['failures'])
        with np.load(verified(receipt_path.with_suffix('.npz'),receipt['sha256'])) as block:
            assert np.array_equal(block['index'], np.setdiff1d(receipt['indices'],[row['index'] for row in receipt['failures']]))
            if len(block['index']):
                blocks.append({key:block[key] for key in block.files})
    assert np.array_equal(covered,ids)
    assert len(failures)==sum(summary['failures'] for summary in summaries)
    values = {key:np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    assert np.array_equal(values['index'],np.setdiff1d(ids,[row['index'] for row in failures]))
    return values, failures


def metric_cells(labels, scores, generators):
    all_metrics = {'ALL':classify_metrics(labels,scores)}
    if generators is not None:
        names = sorted(set(generators[labels==1]))
        assert len(names)==9
        for name in names:
            mask = (labels==0) | (generators==name)
            all_metrics[name] = classify_metrics(labels[mask],scores[mask])
        macro = {key:float(np.mean([all_metrics[name][key] for name in names])) for key in RATES}
        all_metrics['MACRO'] = dict(macro,**{key:None for key in COUNTS})
    return all_metrics


def paired(detector, dataset, group, results, metrics, deltas):
    for (method,seed), values in results.items():
        metrics.append(dict(dataset=dataset,scope=SCOPE,detector=detector,method=method,seed=seed,group=group,
                            threshold_logit=0,**values))
        if method not in VARIANTS:
            continue
        refs = [(NATIVE,0),(OLD,seed),(ALIGNED,0)]
        if method=='feature_first':
            refs.append(('fixed',seed))
        for reference,ref_seed in refs:
            other = results.get((reference,ref_seed))
            if other is None:
                continue
            assert values['N']==other['N']
            delta = {f'delta_{key}':None if values[key] is None else values[key]-other[key]
                     for key in (*COUNTS,*RATES)}
            deltas.append(dict(dataset=dataset,scope=SCOPE,detector=detector,method=method,seed=seed,group=group,
                               threshold_logit=0,reference=reference,reference_seed=ref_seed,**delta))


def render(root, dataset, frame, group, count):
    title = 'Synthbuster' if dataset=='synthbuster' else 'Chameleon'
    description = '9 生成器宏平均' if group=='MACRO' else '全部样本汇总'
    size = len(RUN['detectors'])
    head, step = 83,CARD_HEIGHT+8
    panel = blank(WIDTH,head+size*step)
    canvas = ImageDraw.Draw(panel)
    label(canvas,22,26,title,29,bold=True)
    label(canvas,22,57,f'R21 冻结外测 · {count:,} 张 · {description} · 红色为该列最高值',17,color=MUTED)
    display = dict(dda='DDA',univfd='UnivFD',rine4='RINE',fatformer='FatFormer',c2pclip='C2P-CLIP')
    names = []
    method_order = (NATIVE,'fixed','feature_first')
    for position, detector in enumerate(RUN['detectors']):
        subset = frame[(frame.detector==detector)&(frame.group==group)].set_index('method')
        values = [tuple(subset.loc[method,key] for key in ('ACC','AP','BACC','AUC')) for method in method_order]
        assert all(np.isfinite(value) and 0<=value<=1 for row in values for value in row)
        path = f'tables/{dataset}_{detector}.png'
        table(title,display[detector],values,standalone=True).save(root/path,optimize=True)
        names.append(path)
        panel.paste(table(title,display[detector],values,standalone=False),(0,(head+position*step)*SCALE))
    path = f'tables/{dataset}_overview.png'
    panel.save(root/path,optimize=True)
    return names+[path]


def report(dataset):
    root = ROOT/dataset
    (root/'tables').mkdir(parents=True,exist_ok=True)
    (root/'scores').mkdir(exist_ok=True)
    records, ids, manifest = sample(dataset)
    exclusions, outputs = [], {}
    for detector in RUN['detectors']:
        folder = ROOT/'evaluation'/dataset/detector
        outputs[detector], failures = aggregate(folder,ids,manifest,[metadata(folder/'summary.json')])
        exclusions.extend(dict(item,stage=detector) for item in failures)
    main_only = np.setdiff1d(ids,[item['index'] for item in exclusions])
    old = None
    if dataset=='chameleon':
        folder = ROOT/'evaluation'/dataset/'R05'
        old, failures = aggregate(folder,ids,manifest,
                                  [metadata(folder/f'summary_{index}.json') for index in range(RUN['old_workers'])])
        exclusions.extend(dict(item,stage='R05') for item in failures)
    good = np.setdiff1d(ids,[item['index'] for item in exclusions])
    labels = np.array([row['label'] for row in records])
    generators = np.array([row['generator'] for row in records]) if dataset=='synthbuster' else None
    metrics, deltas, sensitivity = [],[],[]
    for detector in RUN['detectors']:
        reference = legacy_scores(detector,dataset,ids,len(records))
        result = outputs[detector]

        def get_scores(indices, include_old):
            reference_pos = np.searchsorted(ids,indices)
            new_pos = np.searchsorted(result['index'],indices)
            assert np.array_equal(result['index'][new_pos],indices)
            scores = {(name,0):reference[f'{name}_seed0'][reference_pos] for name in (NATIVE,ALIGNED)}
            for method in VARIANTS:
                for seed in SEEDS:
                    scores[method,seed] = result['score_'+token(method,seed)][new_pos]
            if include_old:
                for seed in SEEDS:
                    if old is None:
                        scores[OLD,seed] = reference[f'{OLD}_seed{seed}'][reference_pos]
                    else:
                        old_pos = np.searchsorted(old['index'],indices)
                        assert np.array_equal(old['index'][old_pos],indices)
                        scores[OLD,seed] = old[f'{detector}_score_'+token(OLD,seed)][old_pos]
            return scores,new_pos

        scores, new_pos = get_scores(good,True)
        save_npz(root/'scores'/f'{detector}.npz',dict(index=good,label=labels[good],
                 **{'score_'+token(method,seed):values for (method,seed),values in scores.items()},
                 **{key:value[new_pos] for key,value in result.items() if key.startswith('q_')}))
        by_method = {position:metric_cells(labels[good],score,None if generators is None else generators[good])
                     for position,score in scores.items()}
        for group in by_method[NATIVE,0]:
            paired(detector,dataset,group,{position:values[group] for position,values in by_method.items()},metrics,deltas)
        if len(main_only)!=len(good):
            scores,_ = get_scores(main_only,False)
            for (method,seed),values in scores.items():
                for group,counts in metric_cells(labels[main_only],values,None if generators is None else generators[main_only]).items():
                    sensitivity.append(dict(detector=detector,method=method,seed=seed,group=group,**counts))
    frame = pd.DataFrame(metrics)
    pairs = pd.DataFrame(deltas)
    for key in COUNTS:
        frame[key] = frame[key].astype('Int64')
        pairs['delta_'+key] = pairs['delta_'+key].astype('Int64')
    frame.to_csv(root/'per_seed_group_metrics.csv',index=False)
    pairs.to_csv(root/'per_seed_paired_differences.csv',index=False)
    summary = frame.groupby(['detector','method','group'],sort=False)[list(RATES)].mean().reset_index()
    summary.to_csv(root/'seed_mean_metrics.csv',index=False)
    pairs.groupby(['detector','method','reference','group'],sort=False)[['delta_'+key for key in RATES]].mean().to_csv(
        root/'seed_mean_paired_differences.csv')
    names = ['per_seed_group_metrics.csv','per_seed_paired_differences.csv','seed_mean_metrics.csv',
             'seed_mean_paired_differences.csv','inference_exclusions.json']
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(root/'three_methods_common_sensitivity.csv',index=False)
        names.append('three_methods_common_sensitivity.csv')
    dump(root/'inference_exclusions.json',exclusions)
    source = metadata(R21/'completion.json')
    for name in ('historical_r05_dev_fpr5.csv','training_details.csv','epoch_metrics.csv'):
        reused = pd.read_csv(verified(R21/name,source['files'][name]))
        local = name
        if name!='historical_r05_dev_fpr5.csv':
            reused = reused[reused['variant' if name=='training_details.csv' else 'method'].isin(VARIANTS)]
            local = 'reused_R21_'+name
        reused.to_csv(root/local,index=False)
        names.append(local)
    group = 'MACRO' if dataset=='synthbuster' else 'ALL'
    names.extend(render(root,dataset,summary,group,len(good)))
    names.extend(f'scores/{detector}.npz' for detector in RUN['detectors'])
    dump(root/'completion.json',dict(status='COMPLETE',dataset=dataset,manifest_sha256=manifest,
        scope=SCOPE,group=group,locked=len(ids),paired=len(good),n_three_methods=len(main_only),
        real=int((labels[good]==0).sum()),fake=int((labels[good]==1).sum()),
        inference_exclusions=len(ids)-len(good),files={name:sha(root/name) for name in names}))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset',choices=('synthbuster','chameleon'))
    args = parser.parse_args()
    verify_code()
    report(args.dataset)
