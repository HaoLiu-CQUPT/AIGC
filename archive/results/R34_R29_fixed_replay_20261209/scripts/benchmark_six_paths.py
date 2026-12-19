"""Time each frozen inference path on the same R29 audit images."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps


parser = ArgumentParser()
parser.add_argument('results', type=Path)
parser.add_argument('detector')
parser.add_argument('output', type=Path)
args = parser.parse_args()
r29 = args.results / 'R29_jpeg_probability_crossing_20261202'
r25 = args.results / 'R25_AIGIBench_R21_frozen_20261129'
sys.path.append(str(r29 / 'scripts'))
from shared import CFG, DA, Forwarder, dataset_inputs
from data import aligned, compress, configure_torch, scaler_for, transform
from evaluate import Search, adaptive_score, models_for, score
from r07_common import dump, verified
from selection import FIXED, QUALITIES, gather

sys.path.append(str(r25 / 'scripts'))
from old_framework import reconstruct_with_retry, vae_for
from score import legacy_models, new_models, predict_old


@torch.inference_mode()
def main():
    configure_torch()
    detector = args.detector
    records, _, _, folder, receipt = dataset_inputs(detector, DA)
    models, pilot = models_for(detector)
    r21_models = new_models(detector)
    features_model = {seed: model for (variant, seed), model in r21_models.items()
                      if variant == 'feature_first'}
    fixed_model = {seed: model for (variant, seed), model in r21_models.items()
                   if variant == 'fixed'}
    old = legacy_models(detector)
    vae = vae_for()
    scaler = scaler_for(detector)
    engine = Forwarder(detector, folder)
    archive = verified(r29 / 'pilot' / detector / 'curves.npz', pilot['curves_sha256'])
    with np.load(archive) as saved:
        ids = saved['index'][~saved['fit']]
    assert len(ids) == 100

    ready = []
    for index in ids:
        record = records[index]
        with Image.open(record['source_path']) as image:
            native = (ImageOps.exif_transpose(image) if detector == 'dda' else image).convert('RGB')
        ready.append((native, aligned(record), record))

    def benchmark(method, rows):
        if method == 'baseline':
            engine.forward(((native, 0) for native, _, _ in rows), return_features=False)
            return len(rows), 0
        if method == 'r05':
            for offset in range(0, len(rows), 4):
                group = rows[offset:offset+4]
                triplets = []
                for _, image, record in group:
                    seed = int(hashlib.sha256(record['id'].encode()).hexdigest()[:8], 16)
                    restored = reconstruct_with_retry(image, vae, seed, {detector: engine.adapter}, defaultdict(int))
                    triplets.extend(((image, 0), (image, 80), (restored, 0)))
                _, vectors = engine.forward(triplets)
                predict_old(vectors.reshape(len(group), 3, -1), old)
            return len(rows)*3, len(rows)
        images = [image for _, image, _ in rows]
        raw, original = engine.forward((image, 0) for image in images)
        search = Search(engine, images, raw)
        if method == 'r29_adaptive':
            adaptive_score(search, models, scaler, original, pilot)
        elif method == 'r29_fixed':
            chosen = np.broadcast_to(pilot['qualities'], (len(images), 8))
            score(models, scaler, original, search.selected(chosen), chosen)
        elif method == 'r21_fixed':
            chosen = np.broadcast_to([QUALITIES[int(index)] for index in FIXED], (len(images), 8))
            score(fixed_model, scaler, original, search.selected(chosen), chosen)
        else:
            assert method == 'r21_feature_first'
            all_q = np.broadcast_to(np.asarray(QUALITIES), (len(images), len(QUALITIES)))
            all_views = search.selected(all_q)
            block = np.concatenate((original[:, None], all_views), axis=1)
            features = torch.from_numpy(transform(scaler, block)).to('cuda:0')
            for model in features_model.values():
                picks, _ = model.select(features[:, 0], candidates=features[:, 1:])
                model.classify(features[:, 0], gather(features[:, 1:], picks), picks)[0].cpu()
        return len(images)+int(search.forwards.sum()), 0

    methods = ('baseline', 'r05', 'r21_fixed', 'r21_feature_first', 'r29_adaptive', 'r29_fixed')
    measurements = {method: dict(seconds=0., detector_forwards=0, vae_reconstructions=0) for method in methods}
    for method in methods:
        benchmark(method, ready[:4])
        torch.cuda.synchronize()
    for batch, offset in enumerate(range(0, len(ready), CFG['online_batch'])):
        rows = ready[offset:offset+CFG['online_batch']]
        for method in methods if batch % 2 == 0 else reversed(methods):
            start = perf_counter()
            forwards, vae_calls = benchmark(method, rows)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            item = measurements[method]
            item['seconds'] += seconds
            item['detector_forwards'] += forwards
            item['vae_reconstructions'] += vae_calls
            print(detector, len(rows), method, round(seconds, 3), flush=True)
    engine.close()
    dump(args.output, dict(status='COMPLETE', images=len(ids), detector=detector,
                          manifest_sha256=receipt['manifest_sha256'],
                          device=torch.cuda.get_device_name(), batch=CFG['online_batch'],
                          setup_and_decode_included=False, measurements=measurements))


if __name__ == '__main__':
    main()
