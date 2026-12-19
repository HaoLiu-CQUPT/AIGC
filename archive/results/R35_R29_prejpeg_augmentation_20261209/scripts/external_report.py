"""Generate paired per-seed, per-group and aggregate R35 reports."""

from argparse import ArgumentParser
import shutil

import numpy as np
import pandas as pd

from r07_common import CFG, ROOT, dump, metadata, sha, utc, verified
from external_sources import (DATASETS, DISPLAY, OLD, NATIVE, EXPECTED, HISTORICAL_ADAPTIVE,
                              adaptive_reference, comparison_inputs, external_lock, frozen, score_key,
                              r30_score, select_rows)
from statistics_r21 import COUNTS, RATES, cells, classify_metrics


METRICS=(*COUNTS,*RATES)
DELTAS=tuple(f'delta_{k}' for k in METRICS)
COLUMNS=['dataset','scope','detector','group','method']


def metric_cells(dataset, labels, scores, groups):
    if dataset=='chameleon':
        return cells(labels,scores)
    if dataset!='synthbuster':
        return cells(labels,scores,groups)
    output={'ALL':classify_metrics(labels,scores)}
    names=np.unique(groups[labels==1])
    assert len(names)==9
    for name in names:
        mask=(labels==0)|(groups==name)
        output[name]=classify_metrics(labels[mask],scores[mask])
    output['MACRO']=dict(**{k:float(np.mean([output[g][k] for g in names])) for k in RATES},
                         **{k:output['ALL'][k] if k in ('N','real_n','fake_n') else None for k in COUNTS})
    return output


def assess(dataset):
    freeze_sha=sha(ROOT/'development_freeze.json')
    stored,failures={},[]
    common=None
    for detector in DISPLAY:
        records,ids,refs,receipt,_,_=comparison_inputs(dataset,detector)
        previous=ids
        keys=[(records[i]['id'],records[i]['label'],records[i].get('generator'),records[i]['file_sha256']) for i in ids]
        if common is None:
            common,shared,identities=ids,ids,keys
        assert np.array_equal(shared,ids) and keys==identities
        path=ROOT/'evaluation'/dataset/detector
        summary=metadata(path/'summary.json')
        assert summary['manifest_sha256']==receipt['manifest_sha256']
        assert summary['development_freeze_sha256']==freeze_sha and not summary['augmentation']
        with np.load(verified(path/'scores.npz',summary['scores_sha256'])) as saved:
            data=dict(saved)
        assert np.array_equal(data['index'],np.setdiff1d(previous,[row['index'] for row in summary['failures']]))
        common=np.intersect1d(common,data['index'],assume_unique=True)
        failures.extend(dict(detector=detector,**error) for error in summary['failures'])
        stored[detector]=refs,receipt,summary,data
    assert len(common)>0
    labels=np.array([records[i]['label'] for i in common],dtype='int64')
    groups=np.asarray([records[i].get('generator','') for i in common])
    masks={'paired_main':np.ones(len(common),dtype=bool)}
    if dataset=='aiginow':
        subset=np.asarray([records[i]['subset'] for i in common])
        masks.update({name:subset==name for name in np.unique(subset)})
    if dataset=='genimage':
        key='a01_exact_unseen_diagnostic'
        info=metadata(frozen.R10/'sample_lock.json')
        mask=np.load(verified(frozen.R10/'scope_masks'/f'{key}.npy',info['scope_mask_sha256'][key]))
        masks[key]=mask[common]
    out=ROOT/'reports'/dataset
    out.mkdir(parents=True,exist_ok=True)
    rows,pairs,stats,files=[],[],{},[]
    offsets=np.searchsorted(shared,common)
    for detector,(references,receipt,summary,scored) in stored.items():
        pos=select_rows(scored,common,labels)
        values={key:array[offsets] for key,array in references.items() if key!=(NATIVE,0)}
        values[NATIVE,0]=scored['native_logit'][pos]
        values.update(adaptive_reference(dataset,detector,common,labels,receipt['manifest_sha256']))
        values.update({(arm,seed):scored[score_key(arm,seed)][pos]
                       for arm in CFG['variants'] for seed in CFG['seeds']})
        name=f'paired_{detector}.npz'
        r30_score.save_arrays(out/name,dict(index=common,label=labels,generator=groups,q=scored['q'][pos],
                                           start=scored['start'][pos],probes=scored['probes'][pos],
                                           jpeg_forwards=scored['jpeg_forwards'][pos],
                                           **{score_key(*key):value for key,value in values.items()}))
        files.append(name)
        stats[detector]={key:summary[key] for key in ('d','fallback_grid','mean_probes','mean_jpeg_forwards',
                          'fallback_images','old_native_prediction_disagreements','seconds')}
        for scope,mask in masks.items():
            scored_cells={key:metric_cells(dataset,labels[mask],score[mask],groups[mask])
                          for key,score in values.items()}
            for (method,seed),grouped in scored_cells.items():
                for key,metrics in grouped.items():
                    fields=dict(dataset=dataset,scope=scope,detector=detector,group=key,method=method,seed=seed)
                    rows.append(dict(**fields,threshold_logit=0,**metrics))
                    if method not in CFG['variants']:
                        continue
                    refs=[(NATIVE,0),*( (value,seed) for value in (OLD,HISTORICAL_ADAPTIVE,'fixed','feature_first'))]
                    if method=='native_aug':
                        refs.append(('native_clean',seed))
                    for reference,ref_seed in refs:
                        base=scored_cells[reference,ref_seed][key]
                        pairs.append(dict(**fields,reference=reference,reference_seed=ref_seed,
                                      **{f'delta_{k}':metrics[k]-base[k] if metrics[k] is not None else None
                                         for k in METRICS}))
    measurements,paired=pd.DataFrame(rows),pd.DataFrame(pairs)
    outputs={
        'per_seed_group_metrics.csv':measurements,
        'per_seed_paired_differences.csv':paired,
        'seed_mean_metrics.csv':measurements.groupby(COLUMNS,as_index=False)[list(METRICS)].mean(),
        'seed_mean_paired_differences.csv':paired.groupby([*COLUMNS,'reference'],as_index=False)[list(DELTAS)].mean(),
    }
    for name,frame in outputs.items():
        frame.to_csv(out/name,index=False)
    name='method_comparison.png'
    group='ALL' if dataset=='chameleon' else 'MACRO'
    comparison_plot(dataset,outputs['seed_mean_metrics.csv'],group,len(common),out/name)
    files.extend([*outputs,name])
    dump(out/'completion.json',dict(status='COMPLETE',dataset=dataset,paired=len(common),historical_paired=EXPECTED[dataset],
         primary_group=group,true=int((labels==0).sum()),fake=int((labels==1).sum()),failures=failures,
         per_detector=stats, scopes={key:int(mask.sum()) for key,mask in masks.items()},
         files={f:sha(out/f) for f in files}))


def comparison_plot(dataset,means,group,count,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    selected=means[(means.scope=='paired_main')&(means.group==group)]
    x=np.arange(len(DISPLAY))
    methods=[(NATIVE,'Native original head'),(OLD,'R05 full framework'),(HISTORICAL_ADAPTIVE,'Historical R29'),
             ('native_clean','R35 clean training'),('native_aug','R35 mild training augmentation')]
    for i,(method,label) in enumerate(methods):
        values=selected[selected.method==method].set_index('detector').reindex(DISPLAY)['BACC']
        ax.bar(x+(i-2)*.16,100*values,.15,label=label)
    ax.set(xticks=x,xticklabels=list(DISPLAY.values()),ylabel='BACC (%)',ylim=(0,100))
    ax.set_title(f'{DATASETS[dataset]}  |  {count:,} paired images',loc='left',pad=24)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=5,frameon=False,fontsize=8.3)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def learning_curves():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    history=pd.read_csv(ROOT/'epoch_metrics.csv')
    fig,axes=plt.subplots(5,2,figsize=(11,13),layout='constrained')
    for row,(detector,label) in enumerate(DISPLAY.items()):
        for variant,color in [('native_clean','#315b7e'),('native_aug','#ad532f')]:
            data=history[(history.detector==detector)&(history.variant==variant)]
            for _,series in data.groupby('seed'):
                for col,metric in enumerate(('BACC','total')):
                    ax=axes[row,col]
                    ax.plot(series.epoch,series[f'validation_{metric}'],color=color,alpha=.65,lw=1)
                    ax.plot(series.epoch,series[f'train_{metric}'],color=color,alpha=.28,lw=1,ls='--')
        for col,metric in enumerate(('BACC','Total loss')):
            axes[row,col].set(title=f'{label}  |  {metric}',xlabel='Epoch')
            axes[row,col].grid(axis='y',alpha=.2)
    fig.suptitle('DDA learning curves  |  Solid: validation · Dashed: training  |  Blue: clean · Orange: mild augmentation')
    fig.savefig(ROOT/'learning_curves.png',dpi=150)
    plt.close(fig)


def finish():
    by_dataset,measures,differences={},{},{}
    for dataset in DATASETS:
        path=ROOT/'reports'/dataset/'completion.json'
        info=metadata(path)
        assert info['status']=='COMPLETE'
        by_dataset[dataset]=dict(sha256=sha(path),paired=info['paired'])
        for name,digest in info['files'].items():
            verified(path.parent/name,digest)
        for file,dest in (('seed_mean_metrics.csv',measures),('seed_mean_paired_differences.csv',differences)):
            frame=pd.read_csv(path.parent/file)
            dest[dataset]=frame[(frame.scope=='paired_main')&(frame.group==info['primary_group'])]
    primary,delta=pd.concat(measures.values()),pd.concat(differences.values())
    assert len(primary[['detector','dataset']].drop_duplicates())==30
    effect=delta[(delta.method=='native_aug')&(delta.reference=='native_clean')]
    matrix=effect.pivot(index='detector',columns='dataset',values='delta_BACC').reindex(index=DISPLAY,columns=DATASETS)
    assert matrix.shape==(5,6) and not matrix.isna().any().any()
    for name,frame in {
        'primary_30_cells_metrics.csv':primary,'primary_30_cells_paired_differences.csv':delta,
        'augmentation_delta_BACC_matrix.csv':matrix.reset_index(),
        'equal_weight_30_cells_summary.csv':primary.groupby('method',as_index=False)[list(RATES)].mean(),
        'equal_weight_30_cells_deltas.csv':delta.groupby(['method','reference'],as_index=False)[[f'delta_{k}' for k in RATES]].mean(),
    }.items():
        frame.to_csv(ROOT/name,index=False)
    anchor='historical_r05_dev_fpr5.csv'
    from external_sources import R29
    shutil.copyfile(verified(R29/anchor,metadata(R29/'completion.json')['files'][anchor]),ROOT/anchor)
    report=['# R35 JPEG 前轻增强', '',
            '两组共用原生图像预处理、二分选档、DDA 划分和种子。随机增强仅用于增强组训练。验证和外测均输入干净视图。','',
            '| 鉴伪器 | 六数据集平均增强 ΔBACC（百分点） | 提升数据集 |', '|---|---:|---:|']
    for detector,label in DISPLAY.items():
        diff=matrix.loc[detector]
        report.append(f'| {label} | {100*diff.mean():+.2f} | {int((diff>0).sum())}/6 |')
    report+=['','0 为真图，1 为假图。固定严格 p_fake > 0.5。Chameleon 全样本汇总，其余五套按组等权宏平均。']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    learning_curves()
    outputs=('primary_30_cells_metrics.csv','primary_30_cells_paired_differences.csv','augmentation_delta_BACC_matrix.csv',
             'equal_weight_30_cells_summary.csv','equal_weight_30_cells_deltas.csv',anchor,'REPORT_ZH.md','learning_curves.png')
    freeze=metadata(ROOT/'development_freeze.json')
    dump(ROOT/'completion.json',dict(status='COMPLETE',UTC=utc(),reports=by_dataset,
         primary_augmentation_delta_BACC=float(matrix.to_numpy().mean()),
         files={**freeze['files'],**{name:sha(ROOT/name) for name in outputs}}))


if __name__=='__main__':
    external_lock()
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=[*DATASETS,'all'])
    args=parser.parse_args()
    if args.dataset=='all':
        finish()
    else:
        assess(args.dataset)
