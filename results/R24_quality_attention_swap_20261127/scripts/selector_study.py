import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCAL = json.loads((ROOT/'config.json').read_text())
BASE = ROOT.with_name(LOCAL['reference'])
specification = importlib.util.spec_from_file_location('r23_runner', BASE/'scripts/selector_study.py')
runner = importlib.util.module_from_spec(specification)
specification.loader.exec_module(runner)
CFG = {**runner.CFG, 'variants': LOCAL['variants']}
MLP = runner.SwapSelector
original_lock = runner.lock
original_self_test = runner.self_test

from r07_common import dump, metadata, sha, verified
from statistics_r21 import COUNTS, RATES
import numpy as np
import pandas as pd
import torch
from torch import nn


class QualityProjection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        self.position = nn.Linear(1, 32)
        self.norm = nn.LayerNorm(32)
        self.attention = nn.MultiheadAttention(32, LOCAL['attention_heads'],
                                                dropout=LOCAL['attention_dropout'], batch_first=True)
        self.register_buffer('quality', torch.arange(36, dtype=torch.float32).reshape(1,36,1)/35)

    def forward(self, vectors):
        projected = self.projection(vectors)
        original, jpeg = projected[:, :1], projected[:, 1:]
        tokens = self.norm(jpeg-original+self.position(self.quality))
        interaction, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return torch.cat((original, jpeg+interaction), dim=1)


class AttentionSelector(MLP):
    def __init__(self, dimension):
        super().__init__(dimension)
        self.project = QualityProjection(self.project)


def lock():
    assert LOCAL['detectors'] == CFG['detectors'] and LOCAL['seeds'] == CFG['seeds']
    for base in (BASE, ROOT):
        for name, digest in metadata(base/'code_lock.json')['files'].items():
            verified(base/name, digest)
    runner.ROOT = BASE
    try:
        original_lock()
    finally:
        runner.ROOT = ROOT
    prior = metadata(BASE/'completion.json')
    assert not prior['external_evaluation'] and not prior['light_selector_trained']
    assert {item['detector'] for item in prior['detectors']} == set(CFG['detectors'])


def self_test():
    original_self_test()
    torch.manual_seed(11)
    mlp = MLP(4).eval()
    torch.manual_seed(11)
    model = AttentionSelector(4).eval()
    row = torch.randn(3,37,4)
    with torch.no_grad():
        interaction = model.project.attention.out_proj
        weight, bias = interaction.weight.clone(), interaction.bias.clone()
        interaction.weight.zero_()
        interaction.bias.zero_()
        torch.testing.assert_close(model(row), mlp(row), rtol=0, atol=0)
        interaction.weight.copy_(weight)
        interaction.bias.copy_(bias)
        modified = row.clone()
        modified[:,2] += torch.tensor([1.,-2.,3.,-4.])
        before = model.project(row)
        after = model.project(modified)
        torch.testing.assert_close(before[:,0],after[:,0],rtol=0,atol=0)
        assert not torch.allclose(before[:,3],after[:,3])
    model(row)[:,1:].square().mean().backward()
    grad = model.project.attention.in_proj_weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum()>0


def install():
    runner.ROOT = ROOT
    runner.CFG = CFG
    runner.SwapSelector = AttentionSelector
    runner.lock = lock
    runner.self_test = self_test


def load_matrix(location, receipt, filename):
    with np.load(verified(location/filename,receipt[filename])) as matrix:
        return {name:matrix[name] for name in matrix.files}


def flips(hard_labels, fixed, selected, action, labels):
    right_fixed = (fixed>0)==hard_labels
    right_picked = (selected>0)==hard_labels
    sign = 2*labels-1
    moved = action!=0
    harmful = np.logaddexp(0,-sign*selected) > np.logaddexp(0,-sign*fixed)
    return dict(repaired=int((~right_fixed & right_picked).sum()),
                broken=int((right_fixed & ~right_picked).sum()), swaps=int(moved.sum()),
                increased_BCE=int((moved & harmful).sum()))


def compare(detector, r23_result, current):
    old_folder = BASE/'evaluation'/detector
    new_folder = ROOT/'evaluation'/detector
    r22_folder = runner.UP/'diagnosis'/detector
    r22_result = metadata(r22_folder/'result.json')
    data = load_matrix(r22_folder,r22_result['file_hashes'],'paired_logits.npz')
    truth, groups, logits = (data[name] for name in ('diagnostic_labels','groups','diagnostic_logits'))
    assert np.array_equal(np.bincount(truth),[1250,1250])
    reference = load_matrix(old_folder,r23_result['files'],'actions.npz')
    attention = load_matrix(new_folder,current['files'],'actions.npz')
    assert all(np.array_equal(item['indices'],data['diagnostic_indices'])
               and np.array_equal(item['action_table'],data['search_actions']) for item in (reference,attention))
    originals = [pd.read_csv(verified(folder/'metrics.csv', meta['files']['metrics.csv']))
                 for folder,meta in ((old_folder,r23_result),(new_folder,current))]
    rows, gains, repairs = [], [], []
    for position,seed in enumerate(CFG['seeds']):
        methods = dict(r23_mlp=reference['actions'][position],r24_attention=attention['actions'][position])
        absolute = {}
        correct = {}
        for (method,action),published in zip(methods.items(),originals):
            score = runner.take(logits[position],action)
            absolute[method] = runner.metrics_for(truth,score)
            row = published[(published.seed==seed)&(published.method=='learned')].iloc[0]
            for key,value in absolute[method].items():
                assert abs(float(row[key])-value)<1e-8, (key, seed, method)
            correct[method] = ((score>0)==truth).astype(float)
            repairs.append(dict(detector=detector,seed=seed,method=method,
                                **flips(truth,logits[position,:,0],score,action,truth)))
        difference = correct['r24_attention']-correct['r23_mlp']
        gains.append(difference)
        rows.append(dict(detector=detector,seed=seed,reference='r23_mlp',method='r24_attention',
                         **{metric:absolute['r24_attention'][metric]-absolute['r23_mlp'][metric]
                            for metric in (*COUNTS,*RATES,'BCE')}))
    frame = pd.DataFrame(rows)
    frame.to_csv(new_folder/'paired_vs_r23.csv',index=False)
    pd.DataFrame(repairs).to_csv(new_folder/'switch_outcomes.csv',index=False)
    changes = np.asarray(gains)
    low, high = runner.bootstrap(changes.mean(0),groups)
    return dict(detector=detector,stage2_gate=current['selection_stage_passed'],gain=float(changes.mean()),
                ci95=[low,high],attention_vs_mlp_supported=low>0,
                files={name:sha(new_folder/name) for name in ('paired_vs_r23.csv','switch_outcomes.csv')})


def report():
    install()
    previous = {item['detector']:item for item in metadata(BASE/'completion.json')['detectors']}
    results = []
    for detector in CFG['detectors']:
        new = metadata(ROOT/'evaluation'/detector/'result.json')
        results.append(compare(detector,previous[detector],new))
    runner.summarize()
    original = (ROOT/'REPORT_ZH.md').read_text(encoding='utf-8')
    (ROOT/'REPORT_ZH.md').write_text(original.replace('# R23 特征单换档选择器','# R24 自注意力单换档选择器',1),
                                      encoding='utf-8')
    sections = ['# R24：质量轴自注意力 vs R23 MLP', '',
                '同一 DDA 已见开发诊断子集、冻结 Conv1d 与严格 0.5 阈值；无外测，无轻量训练。', '']
    for item in results:
        detector = item['detector']
        folder = ROOT/'evaluation'/detector
        totals = pd.read_csv(folder/'switch_outcomes.csv').groupby('method').sum(numeric_only=True)
        low,high = item['ci95']
        sections.append(f'## {detector}')
        sections.append(f'相对 R23 MLP 的 BACC：{100*item["gain"]:+.2f} pp，配对 95% CI '
                        f'[{100*low:+.2f}, {100*high:+.2f}]。')
        for name,row in totals.iterrows():
            sections.append(f'- {name}：三 seed 合计换档 {int(row.swaps)} 次，'
                            f'错转对 {int(row.repaired)}，对转错 {int(row.broken)}，'
                            f'真类 BCE 增加 {int(row.increased_BCE)} 次。')
        sections.append('')
    sections.append('逐种子完整增量见 paired_vs_r23.csv；固定、全局、打乱、原头及 R05 对照见 REPORT_ZH.md 和 paired_deltas.csv。')
    name = 'ATTENTION_COMPARISON_ZH.md'
    (ROOT/name).write_text('\n'.join(sections)+'\n',encoding='utf-8')
    completion = metadata(ROOT/'completion.json')
    completion['files'][name] = sha(ROOT/name)
    completion['files']['REPORT_ZH.md'] = sha(ROOT/'REPORT_ZH.md')
    completion['paired_attention'] = results
    dump(ROOT/'completion.json',completion)


if __name__ == '__main__':
    install()
    if sys.argv[1]=='--self-test':
        lock()
        runner.configure_torch()
        self_test()
        print('R24_SELF_TEST_PASSED',flush=True)
    else:
        assert sys.argv[1] in CFG['detectors']
        runner.run(sys.argv[1])
