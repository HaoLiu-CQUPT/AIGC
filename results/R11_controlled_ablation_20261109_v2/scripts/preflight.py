from r07_common import CFG, ROOT, SOURCE, dump, lock, sha
from pathlib import Path
import json
import numpy as np
import torch
from r07_model import Model, input_layout, relative


def read(path):
    return json.loads(path.read_text())


def main():
    lock()
    torch.set_num_threads(2)
    dev = Path(CFG['development'])
    source_cfg = read(dev/'config.json')
    for key in ('detectors', 'qualities', 'seeds', 'batch_size', 'learning_rate',
                'weight_decay', 'max_epochs', 'patience', 'selection', 'early_stopping',
                'contrast_weight_max_each', 'contrast_ramp_epochs', 'supcon_temperature',
                'relative_margin'):
        assert CFG[key] == source_cfg[key], key
    sample = read(dev/'sample_lock.json')
    assert sha(dev/'data_manifest.jsonl') == sample['manifest_sha256']
    assert len(np.load(dev/'common_valid.npy')) == sample['rows'] == 55000
    assert np.load(dev/'common_valid.npy').all()
    assert sha(SOURCE/'data_manifest.jsonl') == sample['dependencies'][str(SOURCE/'data_manifest.jsonl')]
    freeze = read(dev/'development_freeze.json')['files']
    for det, dim in CFG['detectors'].items():
        digests = set()
        for variant in CFG['reused_variants']:
            for seed in CFG['seeds']:
                task = dev/'tasks'/det/f'{variant}_seed{seed}'
                for name in ('best_bacc.pt', 'scaler.joblib', 'result.json'):
                    path = task/name
                    digest = sha(path)
                    assert digest == freeze[path.relative_to(dev).as_posix()], path
                    if name == 'scaler.joblib':
                        digests.add(digest)
        assert len(digests) == 1
        h = torch.tensor(np.array(np.load(dev/'features'/det/'features.npy', mmap_mode='r')[:8]))
        base = Model(dim, 'tcn12_bce', CFG['qualities'])
        states = base.state_dict()
        for variant in CFG['variants']:
            qualities, slots = input_layout(variant, CFG['qualities'], CFG['relative_low_qualities'])
            net = Model(dim, variant, qualities)
            no_vae = variant == 'tcn12_no_vae_bce'
            if no_vae:
                assert not hasattr(net, 'E_R')
                net.load_state_dict({k: v for k, v in states.items() if not k.startswith('E_R.')})
            elif variant.startswith('tcn8_'):
                net.load_state_dict(dict(states, quality_positions=net.quality_positions))
            else:
                net.load_state_dict(states)
            score, rep, z = net(h[:, slots])
            assert torch.isfinite(score).all()
            if no_vae:
                assert (rep[:, 16:] == 0).all()
                assert torch.allclose(score, base.fusion_mlp(rep).flatten())
            elif variant.startswith('tcn8_'):
                assert qualities == list(range(75, 39, -5))
                assert slots == [0, *range(5, 13), 13]
                assert net.jpeg_slots == list(range(1, 9)) and z.shape[1] == 10
                assert torch.equal(net.quality_positions, base.quality_positions[:, 4:])
                labels = torch.arange(len(h)) % 2
                measured = relative(z, labels, net.jpeg_slots, CFG['relative_margin'])
                per_quality = torch.stack([relative(z, labels, [slot], CFG['relative_margin']) for slot in net.jpeg_slots])
                assert torch.allclose(measured, per_quality.mean())
    dump(ROOT/'preflight.json', dict(status='PASSED', development_samples=55000,
                                    reused_models=36, selected_scaler_verified=True,
                                    no_vae_input_shape_verified=True, eight_tcn_and_relative_slots_verified=True))


if __name__ == '__main__':
    main()
