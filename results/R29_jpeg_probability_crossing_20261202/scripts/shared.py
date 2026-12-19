from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from r07_common import CFG, ROOT, metadata, verified

R21 = Path(CFG['r21'])
for name, digest in CFG['upstream_module_sha256'].items():
    verified(R21/name, digest)
sys.path.append(str(R21/'scripts'))

import numpy as np
import torch

from data import DA, aligned, compress, dataset_inputs, frozen_adapter

METHOD = CFG['variants'][0]
ADAPTIVE = 'crossing_adaptive_test'


def original_logits(folder, length):
    receipt = metadata(folder/'completion.json')
    array = np.load(verified(folder/'logits.npy', receipt['logits_sha256']), mmap_mode='r')
    assert array.ndim == 2 and array.shape[0] == length and array.shape[1] in (14, 15), (folder, array.shape)
    # R08 also stores the full-view native logit in column 14. Column 0
    # remains the aligned original, paired with all JPEG branches.
    return array[:, 0]


def sigmoid(values):
    return np.exp(-np.logaddexp(0., -np.asarray(values, dtype=np.float64)))


class Forwarder:
    def __init__(self, detector, folder):
        self.workers = ThreadPoolExecutor(max_workers=CFG['quality_workers'])
        self.adapter = frozen_adapter(detector, folder)
        self.batch = CFG['inference_batch'][detector]
        self.dimension = CFG['detectors'][detector]

    def close(self):
        self.workers.shutdown()
        self.adapter.assert_unchanged()

    def load(self, records, indices):
        def item(index):
            record = records[index]
            try:
                return index, aligned(record), None
            except (OSError, ValueError, AssertionError) as error:
                return index, None, dict(index=int(index), id=record['id'], error=f'{type(error).__name__}: {error}')
        return list(self.workers.map(item, indices))

    def forward(self, jobs, return_features=True):
        jobs = list(jobs)

        def preprocess(job):
            image, quality = job
            if quality:
                image, _ = compress(image, int(quality))
            return self.adapter.tf(image)

        scores = np.empty(len(jobs), dtype='float32')
        vectors = np.empty((len(jobs), self.dimension), dtype='float32') if return_features else None
        with torch.inference_mode():
            for start in range(0, len(jobs), self.batch):
                end = min(start+self.batch, len(jobs))
                images = torch.stack(list(self.workers.map(preprocess, jobs[start:end]))).to('cuda:0')
                score, value = self.adapter.forward(images)
                scores[start:end] = score.cpu().numpy()
                if return_features:
                    vectors[start:end] = value.cpu().numpy()
        assert np.isfinite(scores).all() and (vectors is None or np.isfinite(vectors).all())
        return scores, vectors
