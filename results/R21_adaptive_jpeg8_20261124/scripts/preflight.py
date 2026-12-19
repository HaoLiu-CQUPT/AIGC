from pathlib import Path
import shutil

from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from data import DA, EXPECTED, dataset_inputs, paths, upstream
from external import ALIGNED, NATIVE, OLD, references
from selection import AdaptiveConv, FIXED, NOVEL, QUALITIES, choose, gather, policy_loss
from statistics_r21 import classify_metrics

import numpy as np
import torch


def self_test():
    torch.set_num_threads(2)
    assert len(QUALITIES) == 36 and len(FIXED) == 8 and len(NOVEL) == 28
    test_logits = torch.zeros(3, 36, requires_grad=True)
    greedy, _ = choose(test_logits)
    assert torch.equal(greedy, torch.arange(8).expand(3, -1))
    choices, log_prob = choose(test_logits, True, torch.Generator().manual_seed(19))
    assert torch.all(torch.diff(choices, dim=1)>0)
    cost = torch.tensor([0.1, 0.5, 1.0], requires_grad=True)
    policy_loss(log_prob, cost).backward()
    assert cost.grad is None and torch.isfinite(test_logits.grad).all() and test_logits.grad.abs().sum() > 0
    original, candidates = torch.randn(3, 8), torch.randn(3, 36, 8)
    descriptors = torch.randn(3, 36, 4)
    parameters = []
    for variant in CFG['variants']:
        torch.manual_seed(29)
        net = AdaptiveConv(8, variant)
        parameters.append(net.tcn[0].weight.detach())
        assert sum(isinstance(layer, torch.nn.Conv1d) for layer in net.modules()) == 1
        assert net.tcn[0].kernel_size == (3,)
        picks, log_probability = net.select(original, candidates if variant=='feature_first' else None, descriptors,
                                            sample=variant!='fixed', generator=torch.Generator().manual_seed(7))
        selected = gather(candidates, picks)
        prediction, representation = net.classify(original, selected, picks)
        assert prediction.shape == (3,) and representation.shape == (3, 32)
        loss = prediction.square().mean()
        if log_probability is not None:
            loss = loss+policy_loss(log_probability, prediction.square())
        loss.backward()
        assert net.tcn[0].weight.grad is not None and torch.isfinite(net.tcn[0].weight.grad).all()
        if variant != 'fixed':
            assert net.selector[0].weight.grad.abs().sum() > 0
    assert all(torch.equal(parameters[0], value) for value in parameters[1:])
    assert classify_metrics(np.array([0,0,1,1]), np.array([-1,0,0,1]))['BACC'] == .75
    print('SELF_TEST_PASSED', flush=True)


def main():
    lock()
    self_test()
    trusted = upstream()
    development_bytes = EXPECTED[DA][0]*len(NOVEL)*sum(CFG['detectors'].values())*4
    already_allocated = sum(path.stat().st_size for path in (ROOT/'development_cache').glob('*/novel.npy'))
    free = shutil.disk_usage(ROOT).free
    assert free + already_allocated > development_bytes + 24*1024**3, (free, development_bytes)
    input_receipts, common = {}, {}
    for detector in CFG['detectors']:
        input_receipts[detector] = trusted[detector]
        receipt = trusted[detector]['scalers']['r16']
        verified(Path(receipt['path']), receipt['sha256'])
        for dataset in (DA, *CFG['datasets']):
            records, mask, _, folder, receipt = dataset_inputs(detector, dataset)
            assert (folder/'contract.json').is_file()
            key = ['id', 'source_path', 'aligned_pixel_sha256', 'label', 'content_group' if dataset==DA else 'generator']
            identity = [tuple(record[name] for name in key) for record in records]
            if dataset not in common:
                common[dataset] = identity, mask
            else:
                assert identity == common[dataset][0] and np.array_equal(mask, common[dataset][1]), (detector, dataset)
            if dataset != DA:
                ref = references(detector, dataset, records)
                assert set(ref) == {(NATIVE,0), (ALIGNED,0), *((OLD,seed) for seed in CFG['seeds'])}
                assert all(value.shape == (len(records),) and np.isfinite(value[mask]).all() for value in ref.values())
        print('PREFLIGHT', detector, flush=True)
    dump(ROOT/'preflight.json', dict(status='PASSED', detectors=input_receipts,
         locked_counts={dataset:list(count) for dataset,count in EXPECTED.items()},
         estimated_development_bytes=development_bytes, free_bytes=free,
         source_configuration_sha256=sha(ROOT/'config.json')))


if __name__ == '__main__':
    main()
