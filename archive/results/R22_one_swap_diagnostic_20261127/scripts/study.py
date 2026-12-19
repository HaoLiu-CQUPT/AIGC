import json
import os
from itertools import chain
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config.json').read_text())
UP = ROOT.with_name(CFG['upstream'])
sys.path.insert(0, str(UP/'scripts'))

from r07_common import dump, metadata, sha, utc, verified
from data import DA, OLD_SLOTS, configure_torch, dataset_inputs, scaler_for, transform
from development import grouped_batches, save_model
from external import prior_r11
from selection import AdaptiveConv, FIXED, NOVEL, supervised_contrast
from statistics_r21 import COUNTS, RATES, classify_metrics
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

VARIANT = CFG['variants'][0]
PICKS = np.array([FIXED, *(sorted((*FIXED[:offset], added, *FIXED[offset+1:]))
                          for offset in range(8) for added in NOVEL)], dtype=np.int64)
REFS = ['native_full', 'R05_full_framework', 'r21_fixed', 'same_head_fixed', 'global_swap']


def lock():
    for base in (ROOT, UP):
        for name, digest in metadata(base/'code_lock.json')['files'].items():
            verified(base/name, digest)


def state(stage, **kwargs):
    dump(ROOT/'status.json', dict(stage=stage, UTC=utc(), **kwargs))


def splits(records):
    groups = np.asarray([row['content_group'] for row in records])
    roles = np.asarray([row['role'] for row in records])
    labels = np.asarray([row['label'] for row in records])
    train = np.flatnonzero(roles == 'train')
    validation = np.flatnonzero(roles == 'validation')
    assert len(train) == 50000 and len(validation) == 5000 and len(records) == 55000
    assert len(np.unique(groups[train])) == 24996
    assert set(groups[train]).isdisjoint(groups[validation])
    values, counts = np.unique(groups[validation], return_counts=True)
    assert len(values) == 2500 and np.all(counts == 2)
    for label in (0, 1):
        assert len(np.unique(groups[validation[labels[validation]==label]])) == 2500
    pick = np.random.default_rng(CFG['split_seed']).permutation(values)
    selection = validation[np.isin(groups[validation], pick[:1250])]
    diagnosis = validation[np.isin(groups[validation], pick[1250:])]
    assert len(selection) == len(diagnosis) == 2500
    return train, selection, diagnosis, validation, groups, labels


@torch.inference_mode()
def metrics_for(labels, scores, contrast=None):
    result = classify_metrics(labels, scores)
    result['BCE'] = float(np.logaddexp(0, -(2*labels-1)*scores).mean())
    if contrast is not None:
        result['SupCon'] = contrast
    return result


def inputs(detector):
    records, valid, prior, folder, receipt = dataset_inputs(detector, DA)
    assert valid.all() and all(record['decode_ok'] for record in records)
    cache = UP/'development_cache'/detector
    info = metadata(cache/'completion.json')
    assert info['status'] == 'COMPLETE' and info['rows'] == len(records) and not info['failures']
    assert info['manifest_sha256'] == receipt['manifest_sha256']
    assert info['old_features_hash'] == receipt['features_sha256']
    assert info['novel_qualities'] == [75-index for index in NOVEL]
    verified(folder/'features.npy', receipt['features_sha256'])
    novel = np.load(verified(cache/'novel.npy', info['feature_hash']), mmap_mode='r')
    scaler = scaler_for(detector)
    size = prior.shape[-1]
    assert novel.shape == (len(records), 28, size)
    vectors = torch.empty((len(records), 37, size), device='cuda:0')
    for begin in range(0,len(records),128):
        indices = np.arange(begin,min(begin+128,len(records)))
        fixed = prior[np.ix_(indices,OLD_SLOTS)]
        features = np.empty((len(indices),37,size), dtype='float32')
        features[:,0] = fixed[:,0]
        features[:,np.asarray(FIXED)+1] = fixed[:,1:]
        features[:,np.asarray(NOVEL)+1] = novel[indices]
        features = transform(scaler,features)
        assert np.isfinite(features).all()
        vectors[begin:begin+len(indices)] = torch.from_numpy(features).to('cuda:0')
    return records, vectors, receipt


def action_scores(model, vectors, indices, picks):
    return model.classify(vectors[indices,0], vectors[indices[:,None],picks+1], picks)


@torch.inference_mode()
def assess(model, vectors, indices, labels, y, actions, table):
    model.eval()
    scores, contrast = [], 0.0
    for offset in range(0, len(indices), 256):
        part = indices[offset:offset+256]
        values, relation = action_scores(model, vectors, part, table[actions[offset:offset+256]])
        scores.append(values.cpu().numpy())
        contrast += float(supervised_contrast(relation, y[part]))*len(part)
    return metrics_for(labels[indices], np.concatenate(scores), contrast/len(indices))


def train_head(detector, seed, vectors, train, selection, groups, labels, y, table, receipt):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = AdaptiveConv(vectors.shape[-1], 'fixed').to('cuda:0')
    opt = torch.optim.Adam(head.parameters(), lr=CFG['learning_rate'], weight_decay=CFG['weight_decay'])
    checkpoint_data = ROOT/'tasks'/detector/f'{VARIANT}_seed{seed}'
    checkpoint_data.mkdir(parents=True,exist_ok=True)
    best_path = checkpoint_data/'best.pt'
    result_path = checkpoint_data/'result.json'
    if result_path.is_file():
        result = metadata(result_path)
        head.load_state_dict(torch.load(verified(best_path, result['files']['best.pt']), map_location='cpu', weights_only=True))
        return head.eval(), result
    history, best, peak = [], None, -1
    steps, stale, best_epoch = 0, 0, 0
    started = time.monotonic()
    train_probe = np.random.default_rng(20261130).integers(1,len(PICKS),size=len(train))
    selection_probe = np.random.default_rng(20261201).integers(1,len(PICKS),size=len(selection))
    for epoch in range(1,CFG['max_epochs']+1):
        tick = time.monotonic()
        head.train()
        weight = CFG['supcon_max']*min(1.0,(epoch-1)/CFG['supcon_ramp_epochs'])
        total = np.zeros(4)
        seen = 0
        for batch in grouped_batches(train, groups, rng):
            ids = torch.as_tensor(batch,device='cuda:0')
            actions = rng.integers(1,len(PICKS),size=len(batch))
            opt.zero_grad(set_to_none=True)
            scores, fixed_rel = action_scores(head,vectors,ids,table[0].expand(len(batch),-1))
            changed, swap_rel = action_scores(head,vectors,ids,table[actions])
            target = y[ids]
            parts = torch.stack((functional.binary_cross_entropy_with_logits(scores,target),
                                 functional.binary_cross_entropy_with_logits(changed,target),
                                 supervised_contrast(fixed_rel,target),supervised_contrast(swap_rel,target)))
            loss = (parts[:2].sum()+weight*parts[2:].sum())/2
            loss.backward()
            opt.step()
            total += parts.detach().cpu().numpy()*len(batch)
            seen += len(batch)
            steps += 1
        assert seen == len(train) and np.isfinite(total).all()
        report = dict(epoch=epoch, steps=steps, lambda_supcon=weight, lr=CFG['learning_rate'],
                      fixed_train_BCE=total[0]/seen, swap_train_BCE=total[1]/seen,
                      fixed_train_SupCon=total[2]/seen, swap_train_SupCon=total[3]/seen,
                      train_objective=(total[:2].sum()+weight*total[2:].sum())/(2*seen))
        for name, indices, actions in [('train_fixed',train,np.zeros(len(train),dtype=int)),
                                        ('train_swap',train,train_probe),
                                        ('selection_fixed',selection,np.zeros(len(selection),dtype=int)),
                                        ('selection_swap',selection,selection_probe)]:
            values = assess(head,vectors,indices,labels,y,actions,table)
            report.update({f'{name}_{key}':value for key,value in values.items()})
            report[f'{name}_objective'] = values['BCE']+weight*values['SupCon']
        numerator = report['selection_fixed_TN']+report['selection_fixed_TP']
        key = (numerator,-report['selection_fixed_BCE'])
        if best is None or key > best:
            best, best_epoch = key, epoch
            save_model(best_path, head.state_dict())
        stale = 0 if numerator > peak else stale+1
        peak = max(peak,numerator)
        report.update(stale_epochs=stale, seconds=time.monotonic()-tick, elapsed=time.monotonic()-started)
        history.append(report)
        pd.DataFrame(history).to_csv(checkpoint_data/'history.csv', index=False)
        dump(checkpoint_data/'progress.json', dict(detector=detector, seed=seed, epoch=epoch,
             selection_BACC=report['selection_fixed_BACC'], best_epoch=best_epoch, bad_epochs=stale, elapsed=report['elapsed']))
        print(detector,seed,epoch,report['selection_fixed_BACC'],flush=True)
        if stale >= CFG['patience']:
            break
    head.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True))
    result = dict(detector=detector,variant=VARIANT,seed=seed,train_images=len(train),train_content_groups=len(set(groups[train])),
                  selection_images=len(selection),selection_content_groups=len(set(groups[selection])),calibration_images=0,
                  selected_epoch=best_epoch,epochs_executed=epoch,steps=steps,seconds=time.monotonic()-started,
                  early_stopped=stale>=CFG['patience'],trainable_parameters=sum(p.numel() for p in head.parameters()),
                  manifest_sha256=receipt['manifest_sha256'], files={name:sha(checkpoint_data/name) for name in ('best.pt','history.csv')})
    dump(result_path,result)
    return head.eval(), result


@torch.inference_mode()
def sweep(head, vectors, ids, table):
    result = []
    for offset in range(0,len(ids),64):
        batch = vectors[ids[offset:offset+64]]
        projected = head.P(batch)
        shift = projected[:,None,1:]-projected[:,None,:1]
        sequence = (shift[:,0,table]+head.quality_embedding(table[...,None].float()/35)[None]).reshape(-1,8,32)
        encoded = head.tcn(sequence.transpose(1,2)).mean(-1)
        original = projected[:,0,None,:].expand(-1,len(table),-1).reshape(-1,32)
        relation = head.E_J(torch.cat((original,encoded),dim=1))
        scores = head.fusion_mlp(torch.cat((relation,torch.zeros_like(relation)),dim=1)).reshape(len(batch),len(table))
        if offset == 0:
            check = torch.tensor([0,1,57,224],device=table.device)
            row = torch.as_tensor(ids[:len(batch)],device=table.device)
            for col in check:
                direct = action_scores(head,vectors,row,table[col].expand(len(batch),-1))[0]
                torch.testing.assert_close(scores[:,col],direct,rtol=2e-5,atol=2e-5)
        result.append(scores.cpu().numpy())
    scores = np.concatenate(result)
    assert np.isfinite(scores).all()
    return scores


def references(detector, validation, diagnosis, labels):
    result = prior_r11(detector,DA)
    dev = pd.read_csv(verified(UP/'per_seed_generator_metrics.csv',
                               metadata(UP/'completion.json')['files']['per_seed_generator_metrics.csv']))
    lookup = dev[(dev.detector==detector)&(dev.dataset==DA)&(dev.group=='ALL')].set_index(['method','seed'])
    required = [('native_full',0),*(('R05_full_framework',seed) for seed in CFG['seeds'])]
    for key in required:
        scores = result[key]
        check = metrics_for(labels[validation],scores[validation])
        assert all(int(lookup.loc[key,metric]) == check[metric] for metric in COUNTS)
        assert abs(float(lookup.loc[key,'AUC'])-check['AUC']) < 1e-7
    freeze = metadata(UP/'development_freeze.json')
    for row in metadata(verified(UP/'model_catalog.json',freeze['catalog_sha256'])):
        if row['detector']==detector and row['variant']=='fixed':
            with np.load(verified(UP/row['task']/'validation.npz',row['files']['validation.npz'])) as saved:
                assert np.array_equal(saved['index'],validation) and np.array_equal(saved['label'],labels[validation])
                result['r21_fixed',row['seed']] = saved['score'][np.searchsorted(validation,diagnosis)]
    output = {key:result[key][diagnosis] for key in required}
    output.update({('r21_fixed',seed):result['r21_fixed',seed] for seed in CFG['seeds']})
    return output


def bootstrap(values, groups):
    _, inverse = np.unique(groups,return_inverse=True)
    means = np.bincount(inverse,weights=values)/np.bincount(inverse)
    rng = np.random.default_rng(CFG['bootstrap_seed'])
    draws = np.concatenate([means[rng.integers(len(means),size=(100,len(means)))].mean(1)
                            for _ in range(CFG['bootstrap_repeats']//100)])
    return [float(value) for value in np.quantile(draws,[.025,.975])]


def diagnose(detector, results, matrix, scores_for_selection, train, selection, diagnosis, groups, labels, validation):
    out = ROOT/'diagnosis'/detector
    out.mkdir(parents=True,exist_ok=True)
    target = labels[diagnosis]
    sign = 2*target-1
    signed = matrix*sign[None,:,None]
    count = len(target)
    loc = np.arange(count)
    refs = references(detector,validation,diagnosis,labels)
    reports, pairs, action_rows, difference = [], [], [], []
    global_choice, cross_choice, oracle_choice = [], [], []
    rng = np.random.default_rng(CFG['shuffle_seed'])
    perm = np.repeat(loc[None],CFG['shuffle_repeats'],axis=0)
    for replicate in perm:
        for label in (0,1):
            members = np.flatnonzero(target==label)
            replicate[members] = rng.permutation(members)
    for position, seed in enumerate(CFG['seeds']):
        choosing = np.delete(signed,position,axis=0).mean(0).argmax(1)
        oracle = signed[position].argmax(1)
        tuning = scores_for_selection[position]*(2*labels[selection]-1)[:,None]
        global_action = np.logaddexp(0,-tuning).mean(0).argmin()
        global_choice.append(global_action)
        cross_choice.append(choosing)
        oracle_choice.append(oracle)
        scores = {method:refs[method,0 if method=='native_full' else seed] for method in REFS[:3]}
        scores.update(same_head_fixed=matrix[position,:,0],global_swap=matrix[position,:,global_action],
                      cross_head=matrix[position,loc,choosing],same_head_oracle=matrix[position,loc,oracle])
        correctness = {key:((value>0)==target).astype(float) for key,value in scores.items()}
        shuffled = matrix[position,loc[None],choosing[perm]]
        shuffled_correct = ((shuffled>0)==target[None]).mean(0)
        shuffled_metrics = [metrics_for(target,row) for row in shuffled]
        difference.append({name:correctness['cross_head']-value for name,value in
                           [('same_head_fixed',correctness['same_head_fixed']),('global_swap',correctness['global_swap']),
                            ('label_stratified_shuffle',shuffled_correct)]})
        results_set = {key:metrics_for(target,value) for key,value in scores.items()}
        results_set['label_stratified_shuffle'] = {key:float(np.mean([row[key] for row in shuffled_metrics]))
                                                    for key in shuffled_metrics[0]}
        for method, metrics in results_set.items():
            reports.append(dict(detector=detector,seed=seed,generator='SD2.1',scope=DA,threshold_logit=0,method=method,**metrics))
            for comparator in REFS:
                if comparator!=method:
                    pairs.append(dict(detector=detector,seed=seed,method=method,reference=comparator,
                                 **{key:metrics[key]-results_set[comparator][key] for key in (*COUNTS,*RATES,'BCE')}))
        for method, actions in [('cross_head',choosing),('same_head_oracle',oracle)]:
            for action, number in enumerate(np.bincount(actions,minlength=len(PICKS))):
                action_rows.append(dict(detector=detector,seed=seed,method=method,action=action,
                                        count=int(number), qualities=' '.join(map(str,75-PICKS[action]))))
    summary = pd.DataFrame(reports)
    summary.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'paired_deltas.csv',index=False)
    pd.DataFrame(action_rows).to_csv(out/'action_histogram.csv',index=False)
    np.savez_compressed(out/'paired_logits.npz', search_actions=75-PICKS, selection_indices=selection,
                        diagnostic_indices=diagnosis, selection_labels=labels[selection], diagnostic_labels=target,
                        groups=groups[diagnosis], diagnostic_logits=matrix, selection_logits=scores_for_selection,
                        global_action=global_choice, cross_head_action=cross_choice, oracle_action=oracle_choice)
    means = summary.groupby('method')[list(RATES)+['BCE']].mean()
    means.to_csv(out/'mean_metrics.csv')
    gains = {}
    for ref in difference[0]:
        values = np.stack([item[ref] for item in difference])
        gains[ref] = dict(mean_bacc_delta=float(values.mean()), seed_bacc_deltas=values.mean(1).tolist(),
                          ci95=bootstrap(values.mean(0),groups[diagnosis]))
    minimum = CFG['minimum_bacc_gain']
    stable = (all(gains[ref]['mean_bacc_delta']>=minimum for ref in ('same_head_fixed','global_swap'))
              and all(gains[ref]['ci95'][0]>0 for ref in ('global_swap','label_stratified_shuffle'))
              and sum(delta>0 for delta in gains['global_swap']['seed_bacc_deltas'])>=2)
    dump(out/'result.json',dict(detector=detector,diagnostic_images=count,diagnostic_content_groups=len(set(groups[diagnosis])),
         n_excluded=0, n_failed=0, variants_with_no_swap=len(PICKS), stage1_gate=stable, gains=gains, training=results,
         partition_counts=dict(train=len(train),selection=len(selection),diagnosis=len(diagnosis)),
         file_hashes={name:sha(out/name) for name in ('metrics.csv','mean_metrics.csv','paired_deltas.csv','paired_logits.npz','action_histogram.csv')}))


def summarize():
    receipts = [metadata(ROOT/'diagnosis'/detector/'result.json') for detector in CFG['detectors']]
    passed = all(item['stage1_gate'] for item in receipts)
    heading = '''# R22：同图单换档开发诊断

仅 DDA 开发侧，独立内容组诊断子集 2,500 张（1,250 真、1,250 SD2.1，1,250 组）。没有外测、未训练选择器；所有找档诊断均利用标签。跨头选择只对评分头留一 seed，不对样本留出额外数据；bootstrap 按对照配对的内容组计算。固定严格判假概率 >0.5，无校准。

'''
    text = [heading, f'**阶段一门槛：{"通过" if passed else "未通过"}。** 门槛不是泛化结论。\n']
    for item in receipts:
        detector = item['detector']
        base = ROOT/'diagnosis'/detector
        result = pd.read_csv(verified(base/'mean_metrics.csv', item['file_hashes']['mean_metrics.csv'])).set_index('method')
        text += [f'## {detector}\n','| 方法（3 seeds 均值） | ACC | AP | BACC | AUC | TNR | TPR | FPR |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|']
        for method,row in result.iterrows():
            values = ' | '.join(f'{100*row[key]:.2f}' for key in (*RATES[:7],))
            text.append(f'| {method} | {values} |')
        for ref,gain in item['gains'].items():
            low, high = gain['ci95']
            text.append(f'\n跨头选择相对 {ref} 的 ΔBACC：{gain["mean_bacc_delta"]*100:+.2f} pp，95% CI [{low*100:+.2f}, {high*100:+.2f}]。')
    prior = 'historical_r05_dev_fpr5.csv'
    source = verified(UP/prior,metadata(UP/'completion.json')['files'][prior])
    frame = pd.read_csv(source)
    frame.to_csv(ROOT/prior,index=False)
    text += ['\n同一诊断样本的对照差值、种子指标、TN/FP/FN/TP、训练训练/选模曲线分别在 diagnosis 与 tasks 目录。',
             '历史 R05 的 A01 dev_fpr5 仅见单列 CSV，不与本次 DDA 指标混比。未做跨外部数据集结论。']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    dump(ROOT/'completion.json',dict(stage1_passed=passed,external_evaluation=False,selector_trained=False,
         detectors=receipts,files={name:sha(ROOT/name) for name in ('REPORT_ZH.md',prior)}))


def self_test():
    assert PICKS.shape==(225,8) and len(np.unique(PICKS,axis=0))==225
    assert all(len(set(row)&set(FIXED))==7 for row in PICKS[1:])
    assert np.all(np.diff(PICKS,axis=1)>0)
    head = AdaptiveConv(4,'fixed').eval()
    torch.manual_seed(20261127)
    vectors = torch.randn(5,37,4)
    assert sweep(head,vectors,np.arange(5),torch.from_numpy(PICKS)).shape==(5,225)
    assert bootstrap(np.zeros(8),np.repeat(np.arange(4),2))==[0.0,0.0]


def run(detector):
    lock()
    configure_torch()
    self_test()
    records,vectors,receipt = inputs(detector)
    train,selection,diagnosis,validation,groups,labels = splits(records)
    refs = references(detector,validation,diagnosis,labels)
    assert len(refs)==7
    y = torch.tensor(labels,dtype=torch.float32,device='cuda:0')
    table = torch.tensor(PICKS,device='cuda:0')
    results, heads = [], []
    for seed in CFG['seeds']:
        head,result = train_head(detector,seed,vectors,train,selection,groups,labels,y,table,receipt)
        heads.append(head)
        results.append(result)
    dump(ROOT/'diagnosis'/detector/'freeze.json',dict(stage='HEADS_FROZEN',heads=results,UTC=utc()))
    tuning = np.stack([sweep(head,vectors,selection,table) for head in heads])
    heldout = np.stack([sweep(head,vectors,diagnosis,table) for head in heads])
    diagnose(detector,results,heldout,tuning,train,selection,diagnosis,groups,labels,validation)


if __name__ == '__main__':
    if sys.argv[1]=='--self-test':
        lock()
        configure_torch()
        self_test()
        print('R22_SELF_TEST_PASSED')
    else:
        assert sys.argv[1] in CFG['detectors']
        run(sys.argv[1])
