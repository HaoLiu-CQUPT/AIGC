from argparse import ArgumentParser
import hashlib
import time

from r07_common import CFG, ROOT, dump, lock, metadata, sha
from data import DA, OLD_SLOTS, configure_torch, dataset_inputs, forward_selected, frozen_adapter, loader, scaler_for, transform
from selection import AdaptiveConv, FIXED, NOVEL, QUALITIES, gather, policy_loss, supervised_contrast
from statistics_r21 import classify_metrics

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional


def cache_path(detector):
    return ROOT/'development_cache'/detector


def save_model(path, item):
    temporary = path.with_suffix('.tmp')
    torch.save(item, temporary)
    temporary.replace(path)


def extract(detector):
    records, valid, old, folder, receipt = dataset_inputs(detector, DA)
    adapter = frozen_adapter(detector, folder)
    destination = cache_path(detector)
    destination.mkdir(parents=True, exist_ok=True)
    identifiers = np.flatnonzero(valid)
    stride = CFG['shard_rows']
    dimension = CFG['detectors'][detector]
    feature_path, light_path = destination/'novel.npy', destination/'light.npy'
    target = np.lib.format.open_memmap(feature_path, mode='r+' if feature_path.exists() else 'w+',
                                       dtype='float32', shape=(len(records), len(NOVEL), dimension))
    light = np.lib.format.open_memmap(light_path, mode='r+' if light_path.exists() else 'w+',
                                      dtype='float32', shape=(len(records), 36, 4))
    assert target.shape == (len(records), 28, dimension) and light.shape == (len(records), 36, 4)
    marker = lambda begin: destination/f'shard_{begin//stride:05d}.json'
    start = time.monotonic()
    offset = 0
    while offset < len(identifiers) and marker(offset).exists():
        shard = identifiers[offset:offset+stride]
        saved = metadata(marker(offset))
        assert saved['vectors'] == hashlib.sha256(target[shard].tobytes()).hexdigest()
        assert saved['light'] == hashlib.sha256(light[shard].tobytes()).hexdigest()
        offset += len(shard)
    replay = []
    for index in identifiers[:2]:
        for sample, _, views, error in next(iter(loader(records, [index], adapter, include_fixed=True, workers=0))):
            assert error is None, error
            jobs = [(sample, slot, views[slot]) for slot in FIXED]
            vectors = forward_selected(detector, adapter, jobs)
            fresh = np.stack([vectors[sample, slot] for slot in FIXED])
            history = old[sample, list(OLD_SLOTS[1:])]
            replay.append(float(np.max(np.abs(fresh-history))))
            assert np.allclose(fresh, history, atol=4e-4, rtol=1e-4), (detector, sample, replay[-1])
    done = offset
    for batch in loader(records, identifiers[offset:], adapter):
        jobs = []
        for index, descriptors, views, error in batch:
            if error is not None:
                dump(destination/'failure.json', dict(index=index, id=records[index]['id'], error=error))
                raise ValueError((detector, index, error))
            light[index] = descriptors
            jobs.extend((index, slot, view) for slot, view in zip(NOVEL, views))
        vectors = forward_selected(detector, adapter, jobs)
        for index, *_ in batch:
            target[index] = np.stack([vectors[index, slot] for slot in NOVEL])
        done += len(batch)
        if done % stride == 0 or done == len(identifiers):
            begin = ((done-1)//stride)*stride
            shard = identifiers[begin:done]
            target.flush()
            light.flush()
            dump(marker(begin), dict(rows=len(shard), vectors=hashlib.sha256(target[shard].tobytes()).hexdigest(),
                                     light=hashlib.sha256(light[shard].tobytes()).hexdigest()))
            progress = dict(detector=detector, done=done, total=len(identifiers), seconds=time.monotonic()-start)
            dump(destination/'progress.json', progress)
            print('DEV_FEATURES', progress, flush=True)
    adapter.assert_unchanged()
    assert done == len(identifiers)
    dump(destination/'completion.json', dict(status='COMPLETE', detector=detector, rows=done,
         novel_qualities=[QUALITIES[index] for index in NOVEL], feature_hash=sha(feature_path), light_hash=sha(light_path),
         manifest_sha256=receipt['manifest_sha256'], old_features_hash=receipt['features_sha256'],
         old_Q_replay=replay, seconds=time.monotonic()-start, failures=[]))


def grouped_batches(indices, groups, rng):
    pending = rng.permutation(indices).tolist()
    while pending:
        deferred, batch, seen = [], [], set()
        for index in pending:
            group = groups[index]
            if group in seen:
                deferred.append(index)
                continue
            batch.append(index)
            seen.add(group)
            if len(batch) == CFG['batch_size']:
                yield batch
                batch, seen = [], set()
        if batch:
            yield batch
        pending = deferred


class TrainingData:
    def __init__(self, detector, variant):
        records, valid, historical, _, receipt = dataset_inputs(detector, DA)
        assert valid.all()
        self.receipt = receipt
        self.groups = [record['content_group'] for record in records]
        labels = np.asarray([record['label'] for record in records], dtype=np.int64)
        self.train = np.flatnonzero([record['role'] == 'train' for record in records])
        self.validation = np.flatnonzero([record['role'] == 'validation' for record in records])
        self.train_groups = len({self.groups[index] for index in self.train})
        self.validation_groups = len({self.groups[index] for index in self.validation})
        assert (len(self.train), len(self.validation), self.train_groups, self.validation_groups) == (50000, 5000, 24996, 2500)
        assert {self.groups[index] for index in self.train}.isdisjoint({self.groups[index] for index in self.validation})
        assert np.array_equal(np.bincount(labels[self.train]), [25000, 25000])
        assert np.array_equal(np.bincount(labels[self.validation]), [2500, 2500])
        self.labels = labels
        self.labels_gpu = torch.tensor(labels, dtype=torch.float32, device='cuda:0')
        self.variant = variant
        self.dimension = CFG['detectors'][detector]
        self.scaler = scaler_for(detector)
        self.cache = None
        self.light = None
        self.light_center = None
        self.light_scale = None
        base = cache_path(detector)
        if variant != 'fixed':
            self.cache = metadata(base/'completion.json')
            assert self.cache['manifest_sha256'] == receipt['manifest_sha256']
            novel = np.load(base/'novel.npy', mmap_mode='r')
            assert novel.shape == (len(records), 28, self.dimension)
            if variant == 'light_first':
                light = np.load(base/'light.npy')
                self.light_center = light[self.train, :, 1:].mean(axis=(0, 1), dtype=np.float64).astype('float32')
                self.light_scale = light[self.train, :, 1:].std(axis=(0, 1), dtype=np.float64).astype('float32')
                self.light_scale = np.maximum(self.light_scale, 1e-6)
                light[:, :, 1:] = (light[:, :, 1:]-self.light_center)/self.light_scale
                self.light = torch.as_tensor(light, device='cuda:0')
        width = 9 if variant == 'fixed' else 37
        self.vectors = torch.empty((len(records), width, self.dimension), dtype=torch.float32, device='cuda:0')
        for start in range(0, len(records), 128):
            indices = np.arange(start, min(start+128, len(records)))
            fixed = historical[np.ix_(indices, OLD_SLOTS)]
            if variant == 'fixed':
                data = fixed
            else:
                data = np.empty((len(indices), width, self.dimension), dtype='float32')
                data[:, 0] = fixed[:, 0]
                data[:, np.asarray(FIXED)+1] = fixed[:, 1:]
                data[:, np.asarray(NOVEL)+1] = novel[indices]
            data = transform(self.scaler, data)
            assert np.isfinite(data).all(), (detector, variant, start)
            self.vectors[start:start+len(indices)] = torch.from_numpy(data).to('cuda:0')

    def predict(self, net, indices, sample=False, generator=None):
        index = torch.as_tensor(indices, device='cuda:0')
        original = self.vectors[index, 0]
        if self.variant == 'fixed':
            picks, log_prob = net.select(original)
            selected = self.vectors[index, 1:]
        elif self.variant == 'feature_first':
            candidates = self.vectors[index, 1:]
            picks, log_prob = net.select(original, candidates=candidates, sample=sample, generator=generator)
            selected = gather(candidates, picks)
        else:
            picks, log_prob = net.select(original, light=self.light[index], sample=sample, generator=generator)
            selected = self.vectors[index[:, None], picks+1]
        score, relation = net.classify(original, selected, picks)
        return score, relation, picks, log_prob, self.labels_gpu[index]


def assess(data, net, indices):
    net.eval()
    scores, choices = [], []
    contrast = 0.0
    with torch.inference_mode():
        for offset in range(0, len(indices), 512):
            batch = indices[offset:offset+512]
            score, relation, picks, _, labels = data.predict(net, batch)
            scores.append(score.cpu().numpy())
            choices.append(picks.cpu().numpy())
            contrast += float(supervised_contrast(relation, labels))*len(batch)
    scores, choices = np.concatenate(scores), np.concatenate(choices)
    targets = data.labels[indices]
    report = classify_metrics(targets, scores)
    report['BCE'] = float(np.mean(np.logaddexp(0, scores)-targets*scores))
    report['SupCon'] = contrast/len(indices)
    return report, scores, choices


def train_seed(detector, variant, seed, data):
    out = ROOT/'tasks'/detector/f'{variant}_seed{seed}'
    if (out/'result.json').is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    starting = time.monotonic()
    torch.manual_seed(seed)
    generator = torch.Generator(device='cuda:0').manual_seed(seed+10000)
    rng = np.random.default_rng(seed)
    net = AdaptiveConv(data.dimension, variant).to('cuda:0')
    opt = torch.optim.Adam(net.parameters(), lr=CFG['learning_rate'], weight_decay=CFG['weight_decay'])
    history, peak, stale, steps, best = [], -1, 0, 0, None
    checkpoint = out/'checkpoint.pt'
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']
        generator.set_state(saved['policy_rng'])
        history, peak, stale, steps, best = (saved[name] for name in ('history', 'peak', 'stale', 'steps', 'best'))
        starting -= saved['elapsed']
    for epoch in range(len(history)+1, CFG['max_epochs']+1) if stale < CFG['patience'] else ():
        tick = time.monotonic()
        weight = CFG['supcon_max']*min(1.0, (epoch-1)/CFG['supcon_ramp_epochs'])
        totals, seen = np.zeros(4), 0
        net.train()
        for indices in grouped_batches(data.train, data.groups, rng):
            opt.zero_grad(set_to_none=True)
            score, relation, _, log_prob, labels = data.predict(net, indices, sample=variant != 'fixed', generator=generator)
            costs = functional.binary_cross_entropy_with_logits(score, labels, reduction='none')
            ce, contrast = costs.mean(), supervised_contrast(relation, labels)
            actor = policy_loss(log_prob, costs) if log_prob is not None else ce.new_zeros(())
            loss = ce+weight*contrast+CFG['policy_weight']*actor
            loss.backward()
            opt.step()
            totals += torch.stack((ce, contrast, actor, loss)).detach().cpu().numpy()*len(indices)
            seen += len(indices)
            steps += 1
        assert seen == len(data.train) and np.isfinite(totals).all()
        training, _, _ = assess(data, net, data.train)
        valid, _, picks = assess(data, net, data.validation)
        integer_bacc = valid['TN']*valid['fake_n']+valid['TP']*valid['real_n']
        key = (integer_bacc, -valid['BCE'])
        stale = 0 if integer_bacc > peak else stale+1
        peak = max(peak, integer_bacc)
        if best is None or key > best:
            best = key
            save_model(out/'best_bacc.pt', dict(model=net.state_dict(), epoch=epoch, variant=variant, seed=seed,
                       light_center=None if data.light_center is None else data.light_center.tolist(),
                       light_scale=None if data.light_scale is None else data.light_scale.tolist()))
        record = dict(epoch=epoch, optimizer_steps=steps, bad_epochs=stale, lambda_supcon=weight,
                      epoch_seconds=time.monotonic()-tick, elapsed_seconds=time.monotonic()-starting,
                      **{f'batch_{name}': value/seen for name, value in zip(('BCE', 'SupCon', 'policy', 'total'), totals)},
                      **{f'train_{name}': value for name, value in training.items()},
                      **{f'validation_{name}': value for name, value in valid.items()})
        record.update(train_total=training['BCE']+weight*training['SupCon'],
                      validation_total=valid['BCE']+weight*valid['SupCon'])
        history.append(record)
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
        save_model(checkpoint, dict(model=net.state_dict(), optimizer=opt.state_dict(), rng=rng.bit_generator.state,
                                   policy_rng=generator.get_state(), history=history, peak=peak, stale=stale, steps=steps,
                                   best=best, elapsed=record['elapsed_seconds']))
        dump(ROOT/f'training_progress_{detector}_{variant}.json', dict(detector=detector, variant=variant, seed=seed,
             epoch=epoch, validation_BACC=valid['BACC'], bad_epochs=stale, elapsed_seconds=record['elapsed_seconds']))
        print('TRAIN', detector, variant, seed, epoch, valid['BACC'], valid['BCE'], flush=True)
        if stale >= CFG['patience']:
            break
    selected = torch.load(out/'best_bacc.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(selected['model'])
    valid, scores, picks = assess(data, net, data.validation)
    assert abs(valid['BACC']-history[selected['epoch']-1]['validation_BACC']) < 1e-10
    assert np.all(np.diff(picks, axis=1)>0)
    np.savez_compressed(out/'validation.npz', index=data.validation, label=data.labels[data.validation], score=scores, q=75-picks)
    counts = np.bincount(picks.ravel(), minlength=36)
    dump(out/'result.json', dict(status='COMPLETE', detector=detector, variant=variant, seed=seed,
         selected_epoch=selected['epoch'], executed_epochs=history[-1]['epoch'], steps=steps, early_stopped=stale >= CFG['patience'],
         seconds=time.monotonic()-starting, train_images=len(data.train), val_images=len(data.validation),
         train_content_groups=data.train_groups, val_content_groups=data.validation_groups, calibration_images=0,
         parameters=sum(parameter.numel() for parameter in net.parameters()), manifest=data.receipt['manifest_sha256'],
         development_cache=data.cache, validation_metrics=valid, q_histogram={q:int(count) for q, count in zip(QUALITIES, counts)},
         files={name:sha(out/name) for name in ('best_bacc.pt', 'history.csv', 'validation.npz')}))


def train(detector, variant):
    data = TrainingData(detector, variant)
    for seed in CFG['seeds']:
        train_seed(detector, variant, seed, data)
    dump(ROOT/f'training_summary_{detector}_{variant}.json', dict(status='COMPLETE', detector=detector, variant=variant, seeds=CFG['seeds']))


if __name__ == '__main__':
    lock()
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('mode', choices=['extract', 'train'])
    parser.add_argument('detector', choices=list(CFG['detectors']))
    parser.add_argument('variant', nargs='?', choices=CFG['variants'])
    arguments = parser.parse_args()
    if arguments.mode == 'extract':
        extract(arguments.detector)
    else:
        train(arguments.detector, arguments.variant)
