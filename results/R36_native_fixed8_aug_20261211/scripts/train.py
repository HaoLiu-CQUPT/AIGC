from argparse import ArgumentParser
import time

from r07_common import CFG, ROOT, dump, lock, sha
from shared import DA, dataset_inputs
from bank import plan,signature
from jobs import verify_stage
from r07_common import metadata,verified
from data import configure_torch
from development import assess, grouped_batches, save_model
from selection import AdaptiveConv, supervised_contrast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional


class TrainingData:
    def __init__(self, detector, key):
        self.dimension = CFG['detectors'][detector]
        records, valid, historical, folder, receipt = dataset_inputs(detector, DA)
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
        self.detector, self.records, self.folder, self.receipt = detector, records, folder, receipt
        self.variant = key
        pilot, self.selection_sha256 = plan[detector][key],signature(detector,key)
        self.threshold, self.initial_quality = pilot['d'],pilot['initial_quality']
        self.picks = torch.tensor(75-np.asarray(pilot['qualities']), device='cuda:0')
        validation, audit = self.load_bank('validation_adaptive', self.validation)
        self.val_vectors = validation
        self.val_q = audit['q'].copy()
        self.val_picks = torch.as_tensor(75-self.val_q.astype(np.int64),device='cuda:0')
        self.clean, _ = self.load_bank('train_clean', self.train)
        self.mild,_ = self.load_bank('train_mild', self.train)
        self.positions = np.empty(len(records),dtype='int64')
        self.positions[self.train] = np.arange(len(self.train))
        self.positions[self.validation] = np.arange(len(self.validation))
        self.training = np.zeros(len(records),dtype='bool')
        self.training[self.train] = True

    def load_bank(self, split, ids):
        val=split=='validation_adaptive'
        name='val' if val else split.split('_')[1]
        target=torch.empty((len(ids),9,self.dimension),dtype=torch.float32,device='cuda:0')
        pos=0
        audit=None
        for i,idx in enumerate(np.array_split(ids,1 if val else CFG['lanes'][self.detector])):
            folder=ROOT/'banks'/self.detector/f'{name}_{i}'
            meta=metadata(folder/'completion.json')
            assert meta['manifest']==self.manifest and meta['selection']==sha(ROOT/'selection_freeze.json')
            assert meta['done']==len(idx) and np.array_equal(np.load(folder/'index.npy'),idx)
            vectors=np.load(folder/'features.npy',mmap_mode='r')
            if val:
                j=meta['columns'].index(self.variant)
                audit=np.load(folder/'audit.npy')[:,j]
                vectors=vectors[:,j]
            else:
                qs=[0]+plan[self.detector][self.variant]['qualities']
                slots=[meta['columns'].index(q) for q in qs]
                assert [meta['columns'][x] for x in slots]==qs
            for a in range(0,len(idx),256):
                v=vectors[a:a+256]
                chunk=np.array(v if val else v[:,slots],order='C')
                target[pos:pos+len(chunk)]=torch.from_numpy(chunk)
                pos+=len(chunk)
        assert pos==len(ids)
        return target,audit

    def begin_epoch(self,epoch):
        use_mild=epoch%2==0
        self.vectors=self.mild if use_mild else self.clean
        return 'mild' if use_mild else 'clean'

    def predict(self, net, indices):
        positions=torch.as_tensor(self.positions[indices],device='cuda:0')
        index=torch.as_tensor(indices,device='cuda:0')
        if self.training[indices[0]]:
            vectors=self.vectors[positions]
            picks=self.picks.expand(len(index),-1)
        else:
            vectors=self.val_vectors[positions]
            picks=self.val_picks[positions]
        score, relation = net.classify(vectors[:, 0], vectors[:, 1:], picks)
        return score, relation, picks, None, self.labels_gpu[index]


def train_seed(detector, seed, data):
    out = ROOT/'tasks'/detector/f'{data.variant}_seed{seed}'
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
        view = data.begin_epoch(epoch)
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
        history.append(dict(epoch=epoch, steps=steps, bad_epochs=stale, lambda_supcon=weight, train_view=view,
             epoch_seconds=time.monotonic()-tick, elapsed_seconds=time.monotonic()-started,
             **{f'batch_{name}': value/seen for name, value in zip(('BCE', 'SupCon', 'total'), totals)},
             **{f'{split}_{name}': value for split, report in [('train', training), ('validation', validation)]
                for name, value in dict(report, total=report['BCE']+weight*report['SupCon']).items()}))
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
        save_model(checkpoint, dict(model=net.state_dict(), optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                   history=history, peak=peak, stale=stale, steps=steps, best=best, selection_sha256=data.selection_sha256))
        dump(ROOT/f'training_progress_{detector}_{data.variant}.json', dict(detector=detector, variant=data.variant, seed=seed,
             epoch=epoch, validation_BACC=validation['BACC'], bad_epochs=stale, elapsed_seconds=history[-1]['elapsed_seconds']))
        print('TRAIN', detector, seed, epoch, validation['BACC'], flush=True)
        if stale >= CFG['patience']:
            break
    saved = torch.load(out/'best_bacc.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(saved['model'])
    metrics, scores, picks = assess(data, net, data.validation)
    assert metrics['BACC'] == history[saved['epoch']-1]['validation_BACC']
    assert np.array_equal(75-picks,data.val_q)
    np.savez_compressed(out/'validation.npz', index=data.validation, label=data.labels[data.validation], score=scores, q=75-picks)
    dump(out/'result.json', dict(status='COMPLETE', detector=detector, variant=data.variant, seed=seed,
         selected_epoch=saved['epoch'], executed_epochs=history[-1]['epoch'], steps=steps, early_stopped=stale >= CFG['patience'],
         seconds=time.monotonic()-started, train_images=len(data.train), val_images=len(data.validation),
         train_content_groups=data.group_counts[0], val_content_groups=data.group_counts[1], calibration_images=0,
         parameters=sum(p.numel() for p in net.parameters()), selector_parameters=0, crossing_d=data.threshold, initial_quality=data.initial_quality,
         manifest=data.manifest, selection_sha256=data.selection_sha256, validation_metrics=metrics,
         files={name:sha(out/name) for name in ('best_bacc.pt', 'history.csv', 'validation.npz')}))


if __name__ == '__main__':
    lock()
    configure_torch()
    parser = ArgumentParser()
    parser.add_argument('detector', choices=list(CFG['detectors']))
    parser.add_argument('key')
    args = parser.parse_args()
    verify_stage('dev')
    assert (ROOT/'bank_verification.json').exists()
    data = TrainingData(args.detector,args.key)
    for seed in CFG['seeds']:
        train_seed(args.detector,seed,data)
    dump(ROOT/f'training_summary_{args.detector}_{args.key}.json',dict(status='COMPLETE',seeds=CFG['seeds'],variant=args.key))
