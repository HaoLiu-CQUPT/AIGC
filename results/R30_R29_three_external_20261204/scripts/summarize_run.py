import argparse
from collections import defaultdict
import shutil

import numpy as np
import pandas as pd

from run_common import CFG, DETECTORS, R10, R29, ROOT, SEEDS, dump, lock, read, sha, verified
from frozen import (ADAPTIVE, COUNTS, METHOD, NATIVE, OLD, RATES, REFS, bench_manifest, cells,
                    inputs, now_manifest, reference_file, score_key)


LABELS={NATIVE:'原图原头','native_aligned':'同视野原头',OLD:'R05 完整框架',
        'fixed':'R21 固定八档','feature_first':'R21 先提特征再选八档',
        METHOD:'R29 固定测试',ADAPTIVE:'R29 自适应测试'}


def collect(dataset,detector):
    folder=ROOT/'evaluation'/dataset/detector
    parts=sorted(folder.glob('part*/summary.json'),key=lambda f:int(f.parent.name[4:]))
    data,receipts=defaultdict(list),[]
    for part in parts:
        receipt=read(part)
        assert receipt['parts']==len(parts) and receipt['part']==len(receipts)
        with np.load(verified(part.parent/'scores.npz',receipt['scores_sha256'])) as saved:
            for key in saved.files:
                data[key].append(saved[key])
        receipts.append(receipt)
    assert receipts and len({r['manifest_sha256'] for r in receipts})==1
    payload={key:np.concatenate(arrays) for key,arrays in data.items()}
    assert np.all(np.diff(payload['index'])>0)
    return payload,receipts


def overlap_mask(records, subset):
    return np.array([row['subset']==subset for row in records])


def evaluate(dataset):
    results={}
    receipts={}
    if dataset=='aiginow':
        records,scope=now_manifest()
        official=scope['official_rows']
        old,receipts['R05']=collect(dataset,'R05')
        common=old['index']
        initial=scope['rows']
    elif dataset=='aigibench':
        records,scope=bench_manifest()
        official=read(ROOT/'scope_lock.json')['aigibench']['official_rows']
        initial=read(ROOT/'scope_lock.json')['aigibench']['rows']
        common=None
    else:
        pin=read(R10/'sample_lock.json')
        from run_common import rows
        records=list(rows(verified(R10/'data_manifest.jsonl',pin['manifest_sha256'])))
        official=pin['rows']
        initial=read(ROOT/'scope_lock.json')['genimage']['rows']
        common=None
    for detector in DETECTORS:
        values,receipts[detector]=collect(dataset,detector)
        common=values['index'] if common is None else np.intersect1d(common,values['index'],assume_unique=True)
        results[detector]=values
    assert len(common)
    labels=np.array([records[index]['label'] for index in common],dtype='int64')
    groups=np.array([records[index]['generator'] for index in common])
    masks={'paired_main':np.ones(len(common),dtype='bool')}
    if dataset=='aiginow':
        for subset in sorted({row['subset'] for row in records}):
            masks[subset]=np.array([records[index]['subset']==subset for index in common])
    elif dataset=='genimage':
        scope='a01_exact_unseen_diagnostic'
        mask=np.load(verified(R10/'scope_masks'/f'{scope}.npy',pin['scope_mask_sha256'][scope]))
        masks[scope]=mask[common]
    table,paired,stats=[],[],{}
    for detector,detector_data in results.items():
        pos=np.searchsorted(detector_data['index'],common)
        assert np.array_equal(detector_data['index'][pos],common) and np.array_equal(detector_data['label'][pos],labels)
        values={(method,seed):detector_data[score_key(method,seed)][pos] for method in (METHOD,ADAPTIVE) for seed in SEEDS}
        if dataset=='aiginow':
            r05=np.searchsorted(old['index'],common)
            assert np.array_equal(old['index'][r05],common) and np.array_equal(old['label'][r05],labels)
            for method,seed in REFS:
                key=score_key(method,seed)
                values[method,seed]=old[f'{detector}_{key}'][r05] if method==OLD else detector_data[key][pos]
        else:
            with np.load(reference_file(dataset,detector)) as reference:
                ref_pos=np.searchsorted(reference['index'],common)
                assert np.array_equal(reference['index'][ref_pos],common) and np.array_equal(reference['label'][ref_pos],labels)
                values.update({key:reference[score_key(*key)][ref_pos] for key in REFS})
        stats[detector]=dict(fallbacks=int((detector_data['start'][pos]==0).sum()),
                            mean_probes=float(detector_data['probes'][pos].mean()),
                            mean_adaptive_jpeg_forwards=float(detector_data['adaptive_forwards'][pos].mean()),
                            mean_combined_r29_jpeg_forwards=float(detector_data['combined_r29_forwards'][pos].mean()),
                            gpu_seconds=sum(row['seconds'] for row in receipts[detector]),
                            adaptive_seconds_excluding_read_and_original=sum(row['adaptive_seconds'] for row in receipts[detector]))
        for scope, mask in masks.items():
            for group in np.unique(groups[mask]):
                assert len(set(labels[mask & (groups==group)]))==2, (dataset,scope,group)
            results_by_model={key:cells(labels[mask],v[mask],groups[mask]) for key,v in values.items()}
            for (method,seed), outcome in results_by_model.items():
                for group,metrics in outcome.items():
                    common_fields=dict(dataset=dataset,detector=detector,scope=scope,method=method,seed=seed,group=group)
                    table.append(dict(**common_fields,threshold_logit=0,**metrics))
                    if method in (METHOD,ADAPTIVE):
                        refs=[*REFS,(METHOD,seed)] if method==ADAPTIVE else REFS
                        for ref,ref_seed in refs:
                            if ref_seed not in (0,seed):
                                continue
                            base=results_by_model[ref,ref_seed][group]
                            diff={f'delta_{key}':metrics[key]-base[key] if metrics[key] is not None else None
                                  for key in (*COUNTS,*RATES)}
                            paired.append(dict(**common_fields,reference=ref,reference_seed=ref_seed,**diff))
    return table, paired, dict(official=official,locked=initial,common=len(common),
         real=int((labels==0).sum()),fake=int((labels==1).sum()),groups=len(set(groups)),
         scopes={name:int(mask.sum()) for name,mask in masks.items()},runtime=stats,
         failures=[dict(worker=worker,part=row['part'],**entry) for worker,rs in receipts.items() for row in rs for entry in row['failures']])


def save_reports(out,table,paired):
    frame,deltas=pd.DataFrame(table),pd.DataFrame(paired)
    for key in COUNTS:
        frame[key]=frame[key].astype('Int64')
        deltas['delta_'+key]=deltas['delta_'+key].astype('Int64')
    names=['per_seed_group_metrics.csv','per_seed_paired_differences.csv','seed_mean_metrics.csv',
           'seed_mean_paired_differences.csv']
    columns=['dataset','detector','scope','group','method']
    means=frame.groupby(columns,sort=False)[list(RATES)].mean().reset_index()
    averaged_deltas=deltas.groupby([*columns,'reference'],sort=False)[[f'delta_{k}' for k in (*COUNTS,*RATES)]].mean().reset_index()
    for name, content in zip(names,(frame,deltas,means,averaged_deltas)):
        content.to_csv(out/name,index=False)
    return names,means,averaged_deltas


def summarize(dataset):
    out=ROOT/'reports'/dataset
    out.mkdir(parents=True,exist_ok=True)
    table,paired,info=evaluate(dataset)
    names,means,deltas=save_reports(out,table,paired)
    info['new_training_runs']=0
    metrics=('AUC','ACC','BACC','TNR','TPR','FPR','AP','precision','F1')
    report=[f'# R29 冻结外测 · {dataset}','',
            f"官方范围 {info['official']} 张，锁定配对范围 {info['locked']} 张，最终共同有效 {info['common']} 张，"
            f"真图 {info['real']} 张，假图 {info['fake']} 张，覆盖 {info['groups']} 个生成器或官方组。"
            f"本轮记录 {len(info['failures'])} 条推理失败。",'',
            '0 为真图，1 为假图，高分表示更倾向于假，严格 p_fake > 0.5 判假。下列为组等权宏平均百分比与三种子均值。'
            '混淆矩阵及相对原头、R05 完整框架、R21 与同权重固定八档的完整差值见 CSV。','',
            'R05 使用历史冻结权重，FatFormer 和 C2P-CLIP 使用此前在各自鉴伪器上重训的 R05 完整框架。'
            '历史 R05 开发侧 FPR5 操作点另附。','']
    if dataset=='aiginow':
        report+=['语义和像素子集各自给出完整指标。DDA 重叠排除见样本锁，其他已知外测重叠记录在审计表。','']
    for detector in DETECTORS:
        rows=means[(means.detector==detector)&(means.scope=='paired_main')&(means.group=='MACRO')].set_index('method')
        report += [f'## {detector}','',
                   '| 方法 | '+' | '.join(metrics)+' |','|---|'+'---:|'*len(metrics)]
        for method,label in LABELS.items():
            report.append(f'| {label} | '+' | '.join(f'{100*rows.loc[method,m]:.2f}' for m in metrics)+' |')
        report.append('')
        lines=deltas[(deltas.detector==detector)&(deltas.scope=='paired_main')&(deltas.group=='MACRO')&(deltas.method==ADAPTIVE)]
        for ref in (NATIVE,OLD,'feature_first',METHOD):
            row=lines[lines.reference==ref].iloc[0]
            report.append(f'- 自适应相对{LABELS[ref]}的 BACC、TPR、FPR 变化依次为 '
                          f'{100*row.delta_BACC:+.2f}、{100*row.delta_TPR:+.2f}、{100*row.delta_FPR:+.2f} 个百分点。')
        timing=info['runtime'][detector]
        report += [f"- 自适应平均 JPEG 前向 {timing['mean_adaptive_jpeg_forwards']:.2f} 次，"
                   f"平均探测 {timing['mean_probes']:.2f} 次，固定八档回退 {timing['fallbacks']} 张。",'']
    name='REPORT_ZH.md'
    (out/name).write_text('\n'.join(report),encoding='utf-8')
    dump(out/'completion.json',dict(status='COMPLETE',**info,files={k:sha(out/k) for k in [*names,name]}))


def finish():
    receipts={}
    for dataset in CFG['datasets']:
        report=ROOT/'reports'/dataset/'completion.json'
        receipts[dataset]=dict(sha256=sha(report),common=read(report)['common'])
    reference=read(R29/'completion.json')['files']
    names=('historical_r05_dev_fpr5.csv','training_details.csv','epoch_metrics.csv')
    for name in names:
        shutil.copyfile(verified(R29/name,reference[name]),ROOT/name)
    dump(ROOT/'completion.json',dict(status='COMPLETE',r29_frozen_models=15,new_training_runs=0,reports=receipts,
         files={name:sha(ROOT/name) for name in names}))


if __name__=='__main__':
    lock()
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=[*CFG['datasets'],'all'])
    args=parser.parse_args()
    (finish if args.dataset=='all' else lambda:summarize(args.dataset))()
