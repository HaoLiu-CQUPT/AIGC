import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config.json').read_text())
UP = ROOT.with_name(CFG['upstream'])
sys.path.append(str(UP/'scripts'))

from study import (PICKS, REFS, bootstrap, configure_torch, inputs, lock as prior_lock,
                   metrics_for, references, save_model, splits, sweep)
from r07_common import dump, metadata, sha, verified
from selection import AdaptiveConv, FIXED, NOVEL
from statistics_r21 import COUNTS, RATES

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional


def lock():
    prior_lock()
    for name, digest in metadata(ROOT/'code_lock.json')['files'].items():
        verified(ROOT/name, digest)
    stage = metadata(UP/'completion.json')
    assert stage['stage1_passed'] and not stage['selector_trained']
    assert set(CFG['detectors']) == {item['detector'] for item in stage['detectors'] if item['stage1_gate']}
    assert len(CFG['seeds']) == 3


class SwapSelector(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dimension,32),nn.LayerNorm(32),nn.GELU())
        self.context = nn.Sequential(nn.Linear(32*9,64),nn.GELU(),nn.Linear(64,32))
        self.pair = nn.Sequential(nn.Linear(100,48),nn.GELU(),nn.Linear(48,1))
        self.register_buffer('fixed',torch.tensor(FIXED))
        self.register_buffer('novel',torch.tensor(NOVEL))

    def forward(self, vectors):
        projected = self.project(vectors)
        delta = projected[:,1:]-projected[:,:1]
        fixed = delta[:,self.fixed]
        novel = delta[:,self.novel]
        context = self.context(torch.cat((projected[:,:1],fixed),dim=1).flatten(1))
        shape = (len(vectors),len(FIXED),len(NOVEL))
        removed = fixed[:,:,None,:].expand(*shape,32)
        inserted = novel[:,None,:,:].expand(*shape,32)
        pair_context = context[:,None,None,:].expand(*shape,32)
        removed_q = (self.fixed[None,:,None,None]/35).expand(*shape,1)
        inserted_q = (self.novel[None,None,:,None]/35).expand(*shape,1)
        dif = inserted_q-removed_q
        coordinates = torch.cat((removed_q,inserted_q,dif,dif.abs()),dim=-1)
        actions = self.pair(torch.cat((removed,inserted,pair_context,coordinates),dim=-1)).reshape(len(vectors),-1)
        return functional.pad(actions,(1,0))


def gain_loss(prediction, target):
    scaled = CFG['regression_scale']
    temperature = CFG['temperature']
    regression = functional.smooth_l1_loss(prediction[:,1:]/scaled,target[:,1:]/scaled)
    ranking = functional.kl_div((prediction/temperature).log_softmax(1),
                                (target/temperature).softmax(1), reduction='batchmean')
    return regression+CFG['listwise_weight']*ranking, regression, ranking


def gain_target(matrix, labels, position):
    others = np.delete(matrix,position,axis=0)
    cost = np.logaddexp(0,-(2*labels-1).astype('float32')[None,:,None]*others)
    gain = (cost[:,:,:1]-cost).mean(0)
    assert np.isfinite(gain).all() and np.all(gain[:,0]==0)
    return gain


def actions_for(prediction, threshold):
    if threshold is None:
        return np.zeros(len(prediction),dtype='int64')
    action = prediction[:,1:].argmax(1)+1
    return np.where(prediction[np.arange(len(action)),action]>threshold,action,0)


@torch.inference_mode()
def predict(model, vectors, indices):
    model.eval()
    indices = torch.as_tensor(indices,device=vectors.device)
    return torch.cat([model(vectors[ids]) for ids in indices.split(256)])


def take(matrix, actions):
    return matrix[np.arange(len(actions)),actions]


def criterion(metric):
    return metric['TN']+metric['TP'],-metric['BCE']


def fit(detector, seed, vectors, train, tune, labels, train_matrix, tune_matrix, position):
    task = ROOT/'tasks'/detector/f'seed{seed}'
    task.mkdir(parents=True,exist_ok=True)
    saved_path = task/'best.pt'
    result_path = task/'result.json'
    if result_path.is_file():
        receipt = metadata(result_path)
        return torch.load(verified(saved_path,receipt['files']['best.pt']),map_location='cpu',weights_only=True),receipt
    train_gain = gain_target(train_matrix, labels[train], position)
    tune_gain = gain_target(tune_matrix, labels[tune], position)
    target_train = torch.from_numpy(train_gain).to(vectors.device)
    target_tune = torch.from_numpy(tune_gain).to(vectors.device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SwapSelector(vectors.shape[-1]).to(vectors.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
    indices = torch.as_tensor(train,device=vectors.device)
    history, steps, best, peak, stale = [], 0, None, -1, 0
    start = time.monotonic()
    for epoch in range(1,CFG['max_epochs']+1):
        model.train()
        tick = time.monotonic()
        accumulated = np.zeros(3)
        for batch in np.array_split(rng.permutation(len(train)),(len(train)+CFG['batch_size']-1)//CFG['batch_size']):
            selection = torch.as_tensor(batch,device=vectors.device)
            optimizer.zero_grad(set_to_none=True)
            loss, regression, ranking = gain_loss(model(vectors[indices[selection]]),target_train[selection])
            loss.backward()
            optimizer.step()
            accumulated += torch.stack((loss,regression,ranking)).detach().cpu().numpy()*len(batch)
            steps += 1
        assert np.isfinite(accumulated).all()
        tune_scores_gpu = predict(model,vectors,tune)
        tune_objective,tune_regression,tune_rank = map(float,gain_loss(tune_scores_gpu,target_tune))
        tune_scores = tune_scores_gpu.cpu().numpy()
        assert np.isfinite(tune_scores).all()
        best_this = None
        for threshold_index, threshold in enumerate(CFG['thresholds']):
            action = actions_for(tune_scores,threshold)
            measured = metrics_for(labels[tune],take(tune_matrix[position],action))
            key = (*criterion(measured),threshold_index)
            if best_this is None or key>best_this[0]:
                best_this = key, measured, threshold, float(np.mean(action!=0))
        key, measured, threshold, tuned_swap = best_this
        selected = criterion(measured)
        if best is None or selected>best:
            best = selected
            best_epoch = epoch
            save_model(saved_path,dict(model=model.state_dict(),epoch=epoch,threshold=threshold))
        train_scores = predict(model,vectors,train).cpu().numpy()
        train_action = actions_for(train_scores,threshold)
        train_measured = metrics_for(labels[train],take(train_matrix[position],train_action))
        stale = 0 if key[0]>peak else stale+1
        peak = max(peak,key[0])
        value = dict(epoch=epoch,steps=steps,threshold='never' if threshold is None else threshold,
                     train_loss=accumulated[0]/len(train),train_regression=accumulated[1]/len(train),
                     train_rank_kl=accumulated[2]/len(train),selection_loss=tune_objective,
                     selection_regression=tune_regression,selection_rank_kl=tune_rank,
                     train_swap=float(np.mean(train_action!=0)),selection_swap=tuned_swap,
                     seconds=time.monotonic()-tick,elapsed=time.monotonic()-start,stale=stale)
        value.update({f'train_{name}':metric for name,metric in train_measured.items()})
        value.update({f'selection_{name}':metric for name,metric in measured.items()})
        history.append(value)
        pd.DataFrame(history).to_csv(task/'history.csv',index=False)
        dump(task/'progress.json',dict(detector=detector,seed=seed,epoch=epoch,steps=steps,best_epoch=best_epoch,
             selection_BACC=measured['BACC'],swap_fraction=tuned_swap,bad_epochs=stale,seconds=value['elapsed']))
        print(detector,seed,epoch,measured['BACC'],'swap',tuned_swap,'stale',stale,flush=True)
        if stale>=CFG['patience']:
            break
    saved = torch.load(saved_path,map_location='cpu',weights_only=True)
    receipt = dict(detector=detector,seed=seed,variant=CFG['variants'][0],
                   train_images=len(train),selection_images=len(tune),executed_epochs=epoch,
                   selected_epoch=saved['epoch'],selected_threshold=saved['threshold'],steps=steps,
                   early_stopped=stale>=CFG['patience'],trainable_parameters=sum(p.numel() for p in model.parameters()),
                   seconds=time.monotonic()-start,files={name:sha(task/name) for name in ('best.pt','history.csv')})
    dump(result_path,receipt)
    return saved,receipt


def read_upstream(detector, train, tune, heldout, labels):
    base = UP/'diagnosis'/detector
    result = metadata(base/'result.json')
    assert result['stage1_gate'] and result['partition_counts']==dict(train=len(train),selection=len(tune),diagnosis=len(heldout))
    path = verified(base/'paired_logits.npz',result['file_hashes']['paired_logits.npz'])
    with np.load(path) as data:
        assert np.array_equal(data['search_actions'],75-PICKS) and np.array_equal(data['selection_indices'],tune)
        assert np.array_equal(data['diagnostic_indices'],heldout) and np.array_equal(data['selection_labels'],labels[tune])
        assert np.array_equal(data['diagnostic_labels'],labels[heldout])
        tune_matrix, heldout_matrix, global_action, prior_cross, prior_oracle = (data[name].copy() for name in
            ('selection_logits','diagnostic_logits','global_action','cross_head_action','oracle_action'))
    heads = []
    for seed, item in zip(CFG['seeds'],result['training']):
        assert item['seed']==seed
        head_path = UP/'tasks'/detector/f"{item['variant']}_seed{seed}"/'best.pt'
        state = torch.load(verified(head_path,item['files']['best.pt']),map_location='cpu',weights_only=True)
        dimension = state['P.0.weight'].shape[-1]
        head = AdaptiveConv(dimension,'fixed').to('cuda:0').eval()
        head.load_state_dict(state)
        head.requires_grad_(False)
        heads.append(head)
    return heads,tune_matrix,heldout_matrix,global_action,prior_cross,prior_oracle


def ensemble_shuffle(scores, actions, labels, rng, stratified):
    members = [np.flatnonzero(labels==label) for label in (0,1)] if stratified else [np.arange(len(labels))]
    shuffled_metrics = []
    right = np.zeros(len(labels))
    for _ in range(CFG['shuffle_repeats']):
        order = np.empty(len(labels),dtype='int64')
        for group in members:
            order[group] = rng.permutation(group)
        value = take(scores,actions[order])
        right += (value>0)==labels
        shuffled_metrics.append(metrics_for(labels,value))
    return ({name:float(np.mean([item[name] for item in shuffled_metrics])) for name in shuffled_metrics[0]},
            right/CFG['shuffle_repeats'])


def evaluate(detector, matrix, actions, predicted_gain, global_actions, prior_cross, prior_oracle,
             reference, heldout, labels, groups, train, tune, training):
    folder = ROOT/'evaluation'/detector
    count = len(heldout)
    target = labels[heldout]
    diagnostics = ['same_head_fixed','global_swap','label_stratified_shuffle','unstratified_shuffle']
    rows,pairs,statistics = [],[],{tag:[] for tag in diagnostics}
    seed_output = {}
    rng = np.random.default_rng(CFG['shuffle_seed'])
    for position, seed in enumerate(CFG['seeds']):
        values = matrix[position]
        change = actions[position]
        alone = {method:reference[method,0 if method=='native_full' else seed] for method in REFS[:3]}
        alone.update(same_head_fixed=values[:,0],global_swap=values[:,global_actions[position]],
                     learned=take(values,change),cross_head_label_assisted=take(values,prior_cross[position]),
                     same_head_label_oracle=take(values,prior_oracle[position]))
        metrics = {name:metrics_for(target,value) for name,value in alone.items()}
        right = ((alone['learned']>0)==target).astype(float)
        for tag,stratified in [('label_stratified_shuffle',True),('unstratified_shuffle',False)]:
            measured,correct = ensemble_shuffle(values,change,target,rng,stratified)
            metrics[tag] = measured
            statistics[tag].append(right-correct)
        for tag in diagnostics[:2]:
            statistics[tag].append(right-((alone[tag]>0)==target))
        for name, measured in metrics.items():
            rows.append(dict(detector=detector,seed=seed,scope='dda_diagnostic',generator='SD2.1',method=name,
                             threshold_logit=0,**measured))
            for comparator in [*REFS,*diagnostics[2:]]:
                if comparator!=name:
                    pairs.append(dict(detector=detector,seed=seed,method=name,reference=comparator,
                                      **{key:measured[key]-metrics[comparator][key] for key in (*COUNTS,*RATES,'BCE')}))
        empirical = np.logaddexp(0,-(2*target-1)*values[:,0])-np.logaddexp(0,-(2*target-1)*alone['learned'])
        ranked, frequency = np.unique(change,return_counts=True)
        seed_output[seed] = dict(swap_fraction=float(np.mean(change!=0)),distinct_actions=len(ranked),
                                swap_counts={int(a):int(b) for a,b in zip(ranked,frequency)},
                                mean_realized_BCE_gain=float(empirical.mean()),
                                mean_predicted_BCE_gain=float(take(predicted_gain[position],change).mean()))
    df = pd.DataFrame(rows)
    df.to_csv(folder/'metrics.csv',index=False)
    df.groupby('method')[list(RATES)+['BCE']].mean().to_csv(folder/'mean_metrics.csv')
    pd.DataFrame(pairs).to_csv(folder/'paired_deltas.csv',index=False)
    np.savez_compressed(folder/'actions.npz',indices=heldout,action_table=75-PICKS,actions=actions,
                        predicted_gain=predicted_gain)
    intervals = {}
    for tag,samples in statistics.items():
        values = np.stack(samples)
        intervals[tag] = dict(mean_bacc_delta=float(values.mean()),seed_deltas=values.mean(1).tolist(),
                              ci95=bootstrap(values.mean(0),groups[heldout]))
    gate = (all(intervals[tag]['mean_bacc_delta']>0 for tag in diagnostics[:3])
            and all(intervals[tag]['ci95'][0]>0 for tag in diagnostics[1:3])
            and sum(gain>0 for gain in intervals['global_swap']['seed_deltas'])>=2)
    dump(folder/'result.json',dict(detector=detector,images=dict(train=len(train),selection=len(tune),diagnosis=count),
        groups=dict(train=len(set(groups[train])),selection=len(set(groups[tune])),diagnosis=len(set(groups[heldout]))),
        n_excluded=0,n_failed=0,calibration_images=0,selection_stage_passed=gate,gains=intervals,
        selected_actions=seed_output,training=training,
        files={name:sha(folder/name) for name in ('metrics.csv','mean_metrics.csv','paired_deltas.csv','actions.npz')}))


def run(detector):
    lock()
    configure_torch()
    self_test()
    folder = ROOT/'evaluation'/detector
    folder.mkdir(parents=True,exist_ok=True)
    dump(folder/'progress.json',dict(stage='VERIFYING_CACHED_FEATURES'))
    records,vectors,receipt = inputs(detector)
    train,tune,heldout,validation,groups,labels = splits(records)
    heads,tune_matrix,heldout_matrix,global_actions,prior_cross,prior_oracle = read_upstream(detector,train,tune,heldout,labels)
    table = torch.tensor(PICKS,device=vectors.device)
    dump(folder/'progress.json',dict(stage='DISTILLING_TRAIN_ACTION_GAINS',manifest=receipt['manifest_sha256']))
    outputs = []
    for seed,head in zip(CFG['seeds'],heads):
        outputs.append(sweep(head,vectors,train,table))
        print(detector,'TRAIN_ACTION_MATRIX_READY',seed,outputs[-1].shape,flush=True)
    train_matrix = np.stack(outputs)
    del outputs
    train_records, saved_models = [],[]
    dump(folder/'progress.json',dict(stage='TRAINING_SELECTOR'))
    for position,seed in enumerate(CFG['seeds']):
        saved, info = fit(detector,seed,vectors,train,tune,labels,train_matrix,tune_matrix,position)
        train_records.append(info)
        saved_models.append(saved)
    dump(folder/'freeze.json',dict(stage='FROZEN',models=train_records))
    dump(folder/'progress.json',dict(stage='FROZEN_DIAGNOSTIC_EVALUATION'))
    chosen,predictions = [],[]
    for saved in saved_models:
        model = SwapSelector(vectors.shape[-1]).to(vectors.device).eval()
        model.load_state_dict(saved['model'])
        predicted = predict(model,vectors,heldout).cpu().numpy()
        chosen.append(actions_for(predicted,saved['threshold']))
        predictions.append(predicted)
    reference = references(detector,validation,heldout,labels)
    evaluate(detector,heldout_matrix,np.stack(chosen),np.stack(predictions),global_actions,prior_cross,prior_oracle,
             reference,heldout,labels,groups,train,tune,train_records)


def summarize():
    batches = [metadata(ROOT/'evaluation'/detector/'result.json') for detector in CFG['detectors']]
    passed = all(item['selection_stage_passed'] for item in batches)
    text = ['# R23 特征单换档选择器', '',
            'DDA 已见开发诊断内容组（2,500 图）；选择器冻结后评估，严格判假概率 >0.5，不校准，无外测、无轻量训练。',
            f'**阶段二门槛：{"通过" if passed else "未通过"}。**', '']
    for item in batches:
        detector = item['detector']
        folder = ROOT/'evaluation'/detector
        rates = pd.read_csv(verified(folder/'mean_metrics.csv',item['files']['mean_metrics.csv'])).set_index('method')
        text.extend([f'## {detector}', '', '| 方法（三种子均值） | ACC | AP | BACC | AUC | TNR | TPR | FPR |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for name,value in rates.iterrows():
            formatted = ' | '.join(f'{100*value[key]:.2f}' for key in RATES[:7])
            text.append(f'| {name} | {formatted} |')
        for ref,gain in item['gains'].items():
            low,high = gain['ci95']
            text.append(f'\n相对 {ref}：ΔBACC {100*gain["mean_bacc_delta"]:+.2f} pp，95% CI [{low*100:+.2f}, {high*100:+.2f}]。')
        for seed,value in item['selected_actions'].items():
            text.append(f'\n种子 {seed}：换档 {100*value["swap_fraction"]:.2f}%，共 {value["distinct_actions"]} 个动作（可包含不换）。')
    text.append('\n完整的逐种子、混淆矩阵、原头/R05 配对差值及训练曲线见 evaluation / tasks；历史 A01 dev_fpr5 仅作历史锚点。')
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    history = 'historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(UP/history,metadata(UP/'completion.json')['files'][history]),ROOT/history)
    dump(ROOT/'completion.json',dict(stage2_passed=passed,external_evaluation=False,light_selector_trained=False,
         detectors=batches,files={name:sha(ROOT/name) for name in ('REPORT_ZH.md',history)}))


def self_test():
    probe = SwapSelector(4)
    prediction = probe(torch.randn(2,37,4))
    assert prediction.shape==(2,225) and torch.count_nonzero(prediction[:,0])==0
    matrix = np.zeros((3,2,225),dtype='float32')
    matrix[:,:,1] = 2
    gain = gain_target(matrix,np.array([0,1]),0)
    assert gain[0,1]<0<gain[1,1] and np.all(gain[:,0]==0)
    loss,_,_ = gain_loss(prediction,torch.from_numpy(gain))
    loss.backward()
    assert torch.isfinite(loss) and probe.pair[0].weight.grad.abs().sum()>0
    assert actions_for(gain,0).tolist()==[0,1] and actions_for(gain,None).tolist()==[0,0]


if __name__ == '__main__':
    if sys.argv[1]=='--self-test':
        lock()
        configure_torch()
        self_test()
        print('R23_SELF_TEST_PASSED',flush=True)
    else:
        assert sys.argv[1] in CFG['detectors']
        run(sys.argv[1])
