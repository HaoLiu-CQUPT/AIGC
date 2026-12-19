from argparse import ArgumentParser
from collections import defaultdict
import importlib.util
import shutil

import numpy as np
from PIL import ImageDraw

from inputs import (ADAPTIVE, DETECTORS, NATIVE, OLD, PARAMS, R29, REFS, ROOT, SEEDS, dump, jobs,
                    lock, out_folder, read, reference, score_key, sha, verified)
from run_common import R25
from statistics_r21 import COUNTS, RATES, classify_metrics
from summarize_run import save_reports

TITLES = dict(synthbuster='Synthbuster',chameleon='Chameleon')
DISPLAY = dict(dda='DDA',univfd='UnivFD',rine4='RINE',fatformer='FatFormer',c2pclip='C2P-CLIP')
METHODS = ((NATIVE,'原图原分类头（Baseline）'),('feature_first','R21 先提特征再选八档'),
           (ADAPTIVE,'R29 自适应八档（二分选档）'))
REPORT_METHODS = dict([*METHODS,(OLD,'R05 完整框架'),('native_aligned','同视野原图原头'),('fixed','R21 固定八档')])


def metric_cells(labels,scores,generators):
    results={'ALL':classify_metrics(labels,scores)}
    if generators is not None:
        names=np.unique(generators[labels==1])
        assert len(names)==9
        for name in names:
            mask=(labels==0)|(generators==name)
            results[name]=classify_metrics(labels[mask],scores[mask])
        results['MACRO']=dict(**{name:float(np.mean([results[group][name] for group in names])) for name in RATES},
                              **dict.fromkeys(COUNTS))
    return results


def collected(dataset,detector,indices,manifest):
    data,receipts=defaultdict(list),[]
    for ds,detector_id,part,parts in jobs():
        if (ds,detector_id)!=(dataset,detector):
            continue
        folder=out_folder(ds,detector,part)
        receipt=read(folder/'summary.json')
        assert receipt['status']=='COMPLETE' and receipt['manifest_sha256']==manifest
        assert (receipt['part'],receipt['parts'])==(part,parts)
        expected=np.setdiff1d(indices[part::parts],[error['index'] for error in receipt['failures']])
        with np.load(verified(folder/'scores.npz',receipt['scores_sha256'])) as saved:
            assert np.array_equal(saved['index'],expected)
            for key in saved.files:
                data[key].append(saved[key])
        receipts.append(receipt)
    combined={key:np.concatenate(parts) for key,parts in data.items()}
    order=combined['index'].argsort()
    return {key:value[order] for key,value in combined.items()},receipts


def figure(dataset,means,scope_group,count,output):
    name='scripts/table_style.py'
    path=verified(R25/name,read(R25/'code_lock.json')['files'][name])
    spec=importlib.util.spec_from_file_location('r25_table_style',path)
    style=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    style.METHODS=METHODS
    title=TITLES[dataset]
    height,step=83,style.CARD_HEIGHT+8
    canvas=style.blank(style.WIDTH,height+len(DISPLAY)*step)
    draw=ImageDraw.Draw(canvas)
    style.label(draw,22,26,title,29,bold=True)
    scope='9 生成器宏平均' if scope_group=='MACRO' else '全样本汇总'
    style.label(draw,22,57,f'R29 冻结外测 · {count:,} 张 · {scope} · 红色为各列最高值',17,color=style.MUTED)
    for row,(detector,name) in enumerate(DISPLAY.items()):
        subset=means[(means.detector==detector)&(means.group==scope_group)].set_index('method')
        colors=[tuple(subset.loc[method,key] for key in ('ACC','AP','BACC','AUC')) for method,_ in METHODS]
        panel=style.table(title,name,colors,standalone=False)
        canvas.paste(panel,(0,(height+row*step)*style.SCALE))
    canvas.save(output,optimize=True,dpi=(192,192))


def run(dataset):
    out=ROOT/'reports'/dataset
    out.mkdir(parents=True,exist_ok=True)
    covered,history,scored,receipts={}, {}, {}, {}
    for detector in DETECTORS:
        records,indices,history[detector],scope=reference(dataset,detector)
        scored[detector],receipts[detector]=collected(dataset,detector,indices,scope['manifest_sha256'])
        covered[detector]=scored[detector]['index']
    common=indices
    for result in covered.values():
        common=np.intersect1d(common,result,assume_unique=True)
    labels=np.array([records[i]['label'] for i in common])
    groups=np.array([records[i]['generator'] for i in common]) if dataset=='synthbuster' else None
    ref_positions=np.searchsorted(indices,common)
    table,deltas,stats,errors=[],[],{},[]
    for detector in DETECTORS:
        data=scored[detector]
        pos=np.searchsorted(data['index'],common)
        assert np.array_equal(data['index'][pos],common) and np.array_equal(data['label'][pos],labels)
        scores={key:values[ref_positions] for key,values in history[detector].items()}
        scores.update({(ADAPTIVE,seed):data[score_key(ADAPTIVE,seed)][pos] for seed in SEEDS})
        all_metrics={key:metric_cells(labels,value,groups) for key,value in scores.items()}
        for (method,seed),by_group in all_metrics.items():
            for group,metrics in by_group.items():
                key=dict(dataset=dataset,detector=detector,scope=PARAMS['scope'],group=group,method=method,seed=seed)
                table.append(dict(**key,threshold_logit=0,**metrics))
                if method!=ADAPTIVE:
                    continue
                for ref,ref_seed in REFS:
                    if ref_seed not in (0,seed):
                        continue
                    old=all_metrics[ref,ref_seed][group]
                    assert old['N']==metrics['N']
                    deltas.append(dict(**key,reference=ref,reference_seed=ref_seed,
                         **{f'delta_{k}':metrics[k]-old[k] if metrics[k] is not None else None for k in (*COUNTS,*RATES)}))
        stats[detector]=dict(mean_probes=float(data['probes'][pos].mean()),fallback=int((data['start'][pos]==0).sum()),
                            mean_adaptive_jpeg_forwards=float(data['forwards'][pos].mean()),
                            scorer_seconds=sum(r['seconds'] for r in receipts[detector]),
                            adaptive_seconds_excluding_read_and_original=sum(r['adaptive_seconds'] for r in receipts[detector]))
        errors.extend(dict(detector=detector,part=row['part'],**error)
                      for row in receipts[detector] for error in row['failures'])
    names,means,delta_means=save_reports(out,table,deltas)
    filename=f'{dataset}_three_methods.png'
    figure(dataset,means,scope['group'],len(common),out/filename)
    names.append(filename)
    report_name='REPORT_ZH.md'
    lines=[f'# R29 冻结外测 · {TITLES[dataset]}','',
           f"继承 R26 同样本范围 {scope['paired']:,} 张，最终共同有效 {len(common):,} 张。"
           f"历史对照排除 {scope['inference_exclusions']} 张，本轮新增推理排除 {len(indices)-len(common)} 张。",'',
           '0 为真图，1 为假图。分数越高越倾向于假。严格 p_fake > 0.5 判假。'
           '使用三个既有种子，冻结模型和选档规则。R05 在 FatFormer、C2P-CLIP 上使用历史重训的完整框架。','']
    if dataset=='synthbuster':
        lines.extend(['各生成器使用共同真图池，宏平均按九个生成器等权。全样本汇总中每张真图只计一次。',''])
    metrics=('ACC','AP','BACC','AUC','TNR','TPR','FPR','precision','F1')
    for detector,name in DISPLAY.items():
        rows=means[(means.detector==detector)&(means.group==scope['group'])].set_index('method')
        lines+= [f'## {name}','','| 方法 | '+' | '.join(metrics)+' |','|---|'+'---:|'*len(metrics)]
        for method,display in REPORT_METHODS.items():
            lines.append(f'| {display} | '+' | '.join(f'{100*rows.loc[method,m]:.2f}' for m in metrics)+' |')
        lines.append('')
        selected=delta_means[(delta_means.detector==detector)&(delta_means.group==scope['group'])]
        for ref in (NATIVE,OLD,'feature_first'):
            row=selected[selected.reference==ref].iloc[0]
            lines.append(f'- 相对{REPORT_METHODS[ref]}的 BACC、TPR、FPR 差值依次为 '
                         f'{100*row.delta_BACC:+.2f}、{100*row.delta_TPR:+.2f}、{100*row.delta_FPR:+.2f} 个百分点。')
        record=stats[detector]
        lines += [f"- 平均 {record['mean_probes']:.2f} 次搜索探测、{record['mean_adaptive_jpeg_forwards']:.2f} 次 JPEG 前向，"
                  f"回退 {record['fallback']} 张。",'']
    lines.append('完整的逐种子、逐生成器、宏平均和汇总指标及配对差值收录在 CSV，整数混淆矩阵见逐种子指标表。')
    (out/report_name).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    names.append(report_name)
    dump(out/'completion.json',dict(status='COMPLETE',dataset=dataset,locked=scope['locked'],historical_paired=len(indices),
         common=len(common),true=int((labels==0).sum()),fake=int((labels==1).sum()),runtime=stats,failures=errors,
         files={name:sha(out/name) for name in names}))


def finish():
    reports={}
    for ds in PARAMS['datasets']:
        marker=ROOT/'reports'/ds/'completion.json'
        reports[ds]=dict(common=read(marker)['common'],sha256=sha(marker))
    receipt=read(R29/'completion.json')
    names=('historical_r05_dev_fpr5.csv','training_details.csv','epoch_metrics.csv')
    for name in names:
        shutil.copyfile(verified(R29/name,receipt['files'][name]),ROOT/name)
    dump(ROOT/'completion.json',dict(status='COMPLETE',frozen_models=15,new_training_runs=0,reports=reports,
                                      files={n:sha(ROOT/n) for n in names}))


if __name__=='__main__':
    lock()
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=[*PARAMS['datasets'],'all'])
    args=parser.parse_args()
    if args.dataset=='all':
        finish()
    else:
        run(args.dataset)
