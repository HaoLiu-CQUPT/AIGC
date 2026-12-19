"""Evaluate the frozen R05 full framework with its Q80 and SD2.1 VAE branches."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from audit import ROOT, dump, metadata
from score import (CFG, R10, Archives, adapter_for, compress, feature_batches, legacy_models,
                   load_records, new_models, predict_old, scaler_for, shards, source_images, verified,
                   verify_historical_new, verify_historical_old)


def vae_for():
    from diffusers import AutoencoderKL

    path = Path(metadata(R10/'config.json')['vae_source'])
    verified(path/'config.json', 'd69281aa3f6a0f3c41aaf6778e35464fc6ee8a92e6ac8a8b1eb679f6df6423eb')
    verified(path/'diffusion_pytorch_model.safetensors',
             'a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815')
    return AutoencoderKL.from_pretrained(path, torch_dtype=torch.float16, local_files_only=True,
                                         use_safetensors=True).to('cuda:0').eval().requires_grad_(False)


def isolated_adapter(detector):
    # The upstream repositories each use their own top-level packages with these names.
    names = {'models', 'src', 'clip'}
    saved = {name:module for name,module in sys.modules.copy().items() if name.split('.')[0] in names}
    paths, hub_load = sys.path[:], torch.hub.load
    for name in saved:
        del sys.modules[name]
    try:
        return adapter_for(detector)
    finally:
        sys.path[:] = paths
        torch.hub.load = hub_load
        for name in list(sys.modules):
            if name.split('.')[0] in names:
                del sys.modules[name]
        sys.modules.update(saved)


def convolve_rows(layer, value, tile=64):
    height = value.shape[-2]
    stride = layer.stride[0]
    ph, pw = layer.padding
    kernel_height = layer.dilation[0]*(layer.kernel_size[0]-1)+1
    output_height = (height+2*ph-kernel_height)//stride+1
    result = None
    for start in range(0, output_height, tile):
        end = min(start+tile, output_height)
        first = start*stride-ph
        last = (end-1)*stride-ph+kernel_height
        part = value[:, :, max(0, first):min(height, last), :]
        top, bottom = max(0, -first), max(0, last-height)
        if top or bottom:
            part = F.pad(part, (0, 0, top, bottom))
        block = F.conv2d(part, layer.weight, layer.bias, layer.stride, (0, pw), layer.dilation, layer.groups)
        if result is None:
            result = block.new_empty((value.shape[0], layer.out_channels, output_height, block.shape[-1]))
        result[:, :, start:end, :] = block
    return result


def install_oom_fallback(counters):
    # Preserve the existing full-resolution VAE. Partition only convolutions that exhaust memory.
    forward = torch.nn.Conv2d.forward

    def bounded_conv(layer, value):
        try:
            return forward(layer, value)
        except torch.cuda.OutOfMemoryError:
            if layer.padding_mode != 'zeros' or isinstance(layer.padding, str):
                raise
        torch.cuda.empty_cache()
        counters['row_partitioned_convolutions'] += 1
        return convolve_rows(layer, value)

    return bounded_conv


def reconstruct(image, vae, seed):
    value = torch.from_numpy(np.asarray(image).copy()).to('cuda:0', dtype=torch.float16)
    value = value.permute(2, 0, 1)[None]/255*2-1
    latent = vae.encode(value).latent_dist.sample(generator=torch.Generator(device='cuda:0').manual_seed(seed))
    scale = vae.config.scaling_factor
    decoded = vae.decode((latent*scale)/scale).sample
    if not torch.isfinite(decoded).all():
        raise ValueError('Non-finite frozen VAE reconstruction')
    pixels = ((decoded.float().clamp(-1, 1)+1)/2*255)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8), 'RGB')


def reconstruct_with_retry(image, vae, seed, adapters, counters):
    original = torch.nn.Conv2d.forward
    try:
        torch.nn.Conv2d.forward = install_oom_fallback(counters)
        try:
            return reconstruct(image, vae, seed)
        except torch.cuda.OutOfMemoryError:
            pass
        counters['reconstruction_offload_retries'] += 1
        for adapter in adapters.values():
            adapter.model.to('cpu')
        torch.cuda.empty_cache()
        try:
            return reconstruct(image, vae, seed)
        finally:
            torch.cuda.empty_cache()
            for adapter in adapters.values():
                adapter.model.to('cuda:0')
    finally:
        torch.nn.Conv2d.forward = original


@torch.inference_mode()
def score_old_shard(records, archives, vae, adapters, models, counters):
    payload = defaultdict(list)
    failures = []
    for start in range(0, len(records), 4):
        views = []
        for row in records[start:start+4]:
            try:
                _, _, aligned = source_images(row, archives.get(row['archive']))
                q80, _ = compress(aligned, 80)
                restored = reconstruct_with_retry(aligned, vae, row['vae_seed'], adapters, counters)
            except (OSError, ValueError, torch.cuda.OutOfMemoryError, Image.DecompressionBombError) as error:
                failures.append(dict(index=row['index'], id=row['id'], error=repr(error)))
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                continue
            views.append((row['index'], (aligned, q80, restored)))
        if not views:
            continue
        payload['index'].append(np.array([index for index, _ in views], dtype='int64'))
        for detector, adapter in adapters.items():
            inputs = [adapter.tf(image) for _, triplet in views for image in triplet]
            _, features = feature_batches(adapter, inputs)
            features = features.reshape(len(views), 3, -1)
            for name, values in predict_old(features, models[detector]).items():
                payload[f'{detector}_{name}'].append(values)
    return {key: np.concatenate(values) for key, values in payload.items()}, failures


def old_worker(worker, workers, smoke=False, historical_only=False):
    vae = vae_for()
    adapters = {detector:isolated_adapter(detector) for detector in CFG['detectors']}
    models = {detector:legacy_models(detector) for detector in adapters}
    for detector, fitted in models.items():
        if historical_only:
            verify_historical_new(detector, adapters[detector], new_models(detector), scaler_for(detector))
        verify_historical_old(detector, fitted)
        print('R05_REPLAY_OK', detector, flush=True)
    if historical_only:
        return
    records = load_records()
    counters = defaultdict(int)
    with Archives() as archives:
        def evaluate(part):
            return score_old_shard(part, archives, vae, adapters, models, counters)

        if smoke:
            probe = [next(r for r in records if r['generator']==group and r['label']==label)
                     for group in ('ProGAN', 'SocialRF') for label in (0, 1)]
            data, failures = evaluate(probe)
            assert not failures and len(data['index'])==len(probe), failures
            assert all(not p.requires_grad for p in vae.parameters())
            for adapter in adapters.values():
                adapter.assert_unchanged()
            dump(ROOT/'smoke'/f'R05_{worker}.json',
                 dict(status='PASSED', images=len(probe), detectors=list(adapters), historical_replay=True,
                      row_partitioned_convolutions=counters['row_partitioned_convolutions']))
            return
        out = ROOT/'evaluation'/'R05'
        result = shards(records, out, worker, workers, evaluate)
        assert all(not p.requires_grad for p in vae.parameters())
        for adapter in adapters.values():
            adapter.assert_unchanged()
        dump(out/f'summary_{worker}.json', dict(result, frozen_detectors_unchanged=True, **counters))
