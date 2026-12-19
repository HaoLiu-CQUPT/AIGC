from argparse import ArgumentParser
import time

from r07_common import CFG, ROOT, dump, lock, metadata, sha, verified
from shared import (
    DA, METHOD, OLD_SLOTS, QUALITIES, R21, AdaptiveConv, assess, configure_torch, dataset_inputs,
    grouped_batches, pack_candidates, quality_summary, rms_distances, save_model, scaler_for,
    selected, supervised_contrast,
)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional


class TrainingData:
    def __init__(self, detector):
        self.dimension = CFG['detectors'][detector]
        records, valid, historical, upstream, receipt = dataset_inputs(detector, DA)
        assert valid.all()
        self.groups = [record['content_group'] for record in records]
        self.labels = np.asarray([record['label'] for record in records], dtype='int64')
        self.labels_gpu = torch.as_tensor(self.labels, dtype=torch.float32, device='cuda:0')
        self.train, self.validation = (np.flatnonzero([r['role'] == role for r in records])
                                       for role in ('train', 'validation'))
        train_groups = {self.groups[i] for i in self.train}
        val_groups = {self.groups[i] for i in self.validation}
        assert (len(self.train), len(self.validation), len(train_groups), len(val_groups)) == (50000, 5000, 24996, 2500)
        assert train_groups.isdisjoint(val_groups)
        assert np.bincount(self.labels[self.train]).tolist() == [25000, 25000]
        assert np.bincount(self.labels[self.validation]).tolist() == [2500, 2500]
        self.group_counts = len(train_groups), len(val_groups)
        self.manifest = receipt['manifest_sha256']
        base = R21/'development_cache'/detector
        cache = metadata(base/'completion.json')
        assert cache['status'] == 'COMPLETE' and not cache['failures']
        assert (cache['manifest_sha256'], cache['old_features_hash']) == (self.manifest, receipt['features_sha256'])
        assert cache['rows'] == len(records)
        assert cache['novel_qualities'] == [q for q in QUALITIES if q not in CFG['fixed_qualities']]
        verified(upstream/'features.npy', cache['old_features_hash'])
        novel = np.load(verified(base/'novel.npy', cache['feature_hash']), mmap_mode='r')
        assert novel.shape == (len(records), 28, self.dimension)
        scaler = scaler_for(detector)
        output = ROOT/'selections'/detector
        output.mkdir(parents=True, exist_ok=True)
        archive = output/'development.npz'

        def batches():
            for start in range(0, len(records), 128):
                yield np.arange(start, min(start+128, len(records)))

        if (output/'summary.json').exists():
            info = metadata(output/'summary.json')
            assert info['manifest_sha256'] == self.manifest and info['cache_sha256'] == cache['feature_hash']
            with np.load(verified(archive, info['archive_sha256'])) as saved:
                picks = saved['picks']
            self.threshold = info['threshold']
        else:
            stage = ROOT/f'prepare_progress_{detector}.json'
            grid = np.empty((len(records), 36, 36), dtype='float32')
            for indices in batches():
                block = pack_candidates(historical[np.ix_(indices, OLD_SLOTS)], novel[indices], scaler)
                grid[indices] = rms_distances(block[:, 1:].contiguous())
                if indices[-1] % 2048 == 2047:
                    dump(stage, dict(detector=detector, rows=int(indices[-1])+1, total=len(records)))
            gap = CFG['threshold_reference_gap']
            anchors = np.arange(36-gap)
            self.threshold = float(np.median(grid[self.train[:, None], anchors, anchors+gap]))
            pieces = [selected(grid[indices], self.threshold) for indices in batches()]
            picks, modes, limits, steps = map(np.concatenate, zip(*pieces))
            np.savez_compressed(archive, picks=picks, mode=modes, threshold=limits, step_distance=steps)
            dump(output/'summary.json', dict(detector=detector, threshold=self.threshold,
                 fit_images=len(self.train), fit_distances=len(self.train)*len(anchors),
                 manifest_sha256=self.manifest, cache_sha256=cache['feature_hash'], archive_sha256=sha(archive),
                 **{name:quality_summary(picks[ids], modes[ids], limits[ids], steps[ids])
                    for name, ids in [('train', self.train), ('validation', self.validation)]}))

        self.picks = torch.from_numpy(picks.astype('int64')).to('cuda:0')
        self.vectors = torch.empty((len(records), 9, self.dimension), dtype=torch.float32, device='cuda:0')
        for indices in batches():
            block = pack_candidates(historical[np.ix_(indices, OLD_SLOTS)], novel[indices], scaler)
            index = torch.from_numpy(indices).to('cuda:0')
            self.vectors[index, 0] = block[:, 0]
            self.vectors[index, 1:] = block[torch.arange(len(indices), device='cuda:0')[:, None], self.picks[index]+1]
        self.selection_sha256 = sha(output/'summary.json')

    def predict(self, net, indices):
        index = torch.as_tensor(indices, device='cuda:0')
        vectors, picks = self.vectors[index], self.picks[index]
        score, relation = net.classify(vectors[:, 0], vectors[:, 1:], picks)
        return score, relation, picks, None, self.labels_gpu[index]


def train_seed(detector, seed, data):
    out = ROOT/'tasks'/detector/f'{METHOD}_seed{seed}'
    if (out/'result.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = AdaptiveConv(data.dimension, 'fixed').to('cuda:0')
    optimizer = torch.optim.Adam(net.parameters(), lr=CFG['learning_rate'], weight_decay=CFG['weight_decay'])
    history, peak, stale, steps, best = [], -1, 0, 0, None
    checkpoint = out/'checkpoint.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['selection_sha256'] == data.selection_sha256
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng']
        history, peak, stale, steps, best = (state[name] for name in ('history', 'peak', 'stale', 'steps', 'best'))
        started -= history[-1]['elapsed_seconds']
    for epoch in range(len(history)+1, CFG['max_epochs']+1) if stale < CFG['patience'] else ():
        tick = time.monotonic()
        weight = CFG['supcon_max']*min(1., (epoch-1)/CFG['supcon_ramp_epochs'])
        totals, seen = np.zeros(3), 0
        net.train()
        for indices in grouped_batches(data.train, data.groups, rng):
            optimizer.zero_grad(set_to_none=True)
            scores, relations, _, _, labels = data.predict(net, indices)
            bce = functional.binary_cross_entropy_with_logits(scores, labels)
            contrast = supervised_contrast(relations, labels)
            loss = bce + weight*contrast
            loss.backward()
            optimizer.step()
            totals += torch.stack((bce, contrast, loss)).detach().cpu().numpy()*len(indices)
            steps += 1
            seen += len(indices)
        assert seen == len(data.train) and np.isfinite(totals).all()
        training, _, _ = assess(data, net, data.train)
        validation, _, _ = assess(data, net, data.validation)
        rank = validation['TN']*validation['fake_n'] + validation['TP']*validation['real_n']
        key = rank, -validation['BCE']
        stale = 0 if rank > peak else stale+1
        peak = max(rank, peak)
        if best is None or key > best:
            best = key
            save_model(out/'best_bacc.pt', dict(model=net.state_dict(), seed=seed, epoch=epoch,
                                               threshold=data.threshold, selection_sha256=data.selection_sha256))
        history.append(dict(epoch=epoch, steps=steps, bad_epochs=stale, lambda_supcon=weight,
             epoch_seconds=time.monotonic()-tick, elapsed_seconds=time.monotonic()-started,
             **{f'batch_{name}': value/seen for name, value in zip(('BCE', 'SupCon', 'total'), totals)},
             **{f'{split}_{name}': value for split, report in [('train', training), ('validation', validation)]
                for name, value in dict(report, total=report['BCE']+weight*report['SupCon']).items()}))
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
        save_model(checkpoint, dict(model=net.state_dict(), optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                   history=history, peak=peak, stale=stale, steps=steps, best=best, selection_sha256=data.selection_sha256))
        dump(ROOT/f'training_progress_{detector}_{METHOD}.json', dict(detector=detector, variant=METHOD, seed=seed,
             epoch=epoch, validation_BACC=validation['BACC'], bad_epochs=stale, elapsed_seconds=history[-1]['elapsed_seconds']))
        print('TRAIN', detector, seed, epoch, validation['BACC'], flush=True)
        if stale >= CFG['patience']:
            break
    saved = torch.load(out/'best_bacc.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(saved['model'])
    metrics, scores, picks = assess(data, net, data.validation)
    assert metrics['BACC'] == history[saved['epoch']-1]['validation_BACC']
    np.savez_compressed(out/'validation.npz', index=data.validation, label=data.labels[data.validation], score=scores, q=75-picks)
    dump(out/'result.json', dict(status='COMPLETE', detector=detector, variant=METHOD, seed=seed,
         selected_epoch=saved['epoch'], executed_epochs=history[-1]['epoch'], steps=steps, early_stopped=stale >= CFG['patience'],
         seconds=time.monotonic()-started, train_images=len(data.train), val_images=len(data.validation),
         train_content_groups=data.group_counts[0], val_content_groups=data.group_counts[1], calibration_images=0,
         parameters=sum(p.numel() for p in net.parameters()), selector_parameters=0, threshold=data.threshold,
         manifest=data.manifest, selection_sha256=data.selection_sha256, validation_metrics=metrics,
         files={name:sha(out/name) for name in ('best_bacc.pt', 'history.csv', 'validation.npz')}))


if __name__ == '__main__':
    lock()
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('detector', choices=list(CFG['detectors']))
    args = parser.parse_args()
    data = TrainingData(args.detector)
    for seed in CFG['seeds']:
        train_seed(args.detector, seed, data)
    dump(ROOT/f'training_summary_{args.detector}_{METHOD}.json', dict(status='COMPLETE', seeds=CFG['seeds']))
