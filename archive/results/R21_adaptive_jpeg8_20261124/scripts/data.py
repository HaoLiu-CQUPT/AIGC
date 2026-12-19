from functools import lru_cache
import hashlib
import io
from pathlib import Path
import sys

import joblib
import numpy as np
from PIL import Image, ImageOps, features, __version__ as pillow_version
import torch
from torch.utils.data import DataLoader

from r07_common import CFG, ROOT, metadata, rows, sha, verified
from selection import FIXED, NOVEL, QUALITIES

R10 = Path(CFG['r10'])
R16 = Path(CFG['r16'])
R20 = Path(CFG['r20'])
DA = 'dda_validation'
OLD_SLOTS = (0, *range(5, 13))
JPEG = dict(subsampling=2, optimize=False, progressive=False, independent_from_same_aligned_x=True)
EXPECTED = {DA: (55000, 55000), 'a01': (152581, 152581), 'genimage': (100000, 99991)}


def paths(detector, dataset):
    clip = detector in ('univfd', 'rine4')
    if dataset == DA:
        base = Path(CFG['r07' if clip else 'r09' if detector == 'dda' else 'r08'])
        return (base/'data_manifest.jsonl', base/'common_valid.npy',
                base/('features' if clip or detector == 'dda' else 'development_features')/detector)
    if dataset == 'genimage':
        return R10/'data_manifest.jsonl', R10/'common_valid.npy', R10/'features'/detector
    base = Path(CFG['r07_a01' if clip else 'r09_a01' if detector == 'dda' else 'r08'])
    if clip or detector == 'dda':
        return base/'data_manifest.jsonl', base/'common_valid.npy', base/'features'/detector
    return base/'external_manifest.jsonl', base/'external_common_valid.npy', base/'external_features'/detector


@lru_cache(maxsize=1)
def upstream():
    return metadata(R20/'preflight.json')['detectors']


def dataset_inputs(detector, dataset):
    manifest, validity, folder = paths(detector, dataset)
    receipt = upstream()[detector]['datasets'][dataset]
    records = rows(verified(manifest, receipt['manifest_sha256']))
    valid = np.load(verified(validity, receipt['valid_sha256']))
    if dataset == 'genimage':
        flag = CFG['datasets'][dataset]
        lock = metadata(R10/'sample_lock.json')
        valid &= np.load(verified(R10/'scope_masks'/f'{flag}.npy', lock['scope_mask_sha256'][flag]))
    assert (len(records), int(valid.sum())) == EXPECTED[dataset]
    assert all(record['index'] == index for index, record in enumerate(records))
    completion = metadata(folder/'completion.json')
    assert completion['features_sha256'] == receipt['features_sha256']
    vectors = np.load(folder/'features.npy', mmap_mode='r')
    assert vectors.shape == (len(records), 14, CFG['detectors'][detector])
    return records, valid, vectors, folder, receipt


def scaler_for(detector):
    receipt = upstream()[detector]['scalers']['r16']
    return joblib.load(verified(Path(receipt['path']), receipt['sha256']))


def transform(scaler, array):
    return scaler.transform(array.reshape(-1, array.shape[-1])).reshape(array.shape).astype('float32')


def aligned(record):
    raw = Path(record['source_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == record['file_sha256'], record['id']
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
    left, top = record['crop_left'], record['crop_top']
    value = rgb.crop((left, top, left+record['aligned_width'], top+record['aligned_height']))
    assert hashlib.sha256(str(value.size).encode()+value.tobytes()).hexdigest() == record['aligned_pixel_sha256'], record['id']
    return value


def compress(image, quality):
    with io.BytesIO() as output:
        image.save(output, 'JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
        length = output.tell()
        output.seek(0)
        with Image.open(output) as jpeg:
            return jpeg.convert('RGB'), length


def describe(original, view, length, index):
    delta = original-np.asarray(view.convert('L'), dtype=np.int16)
    horizontal = np.abs(np.diff(delta, axis=1)).mean() if delta.shape[1] > 1 else 0
    vertical = np.abs(np.diff(delta, axis=0)).mean() if delta.shape[0] > 1 else 0
    return (index/35, np.log1p(length/delta.size), np.abs(delta).mean()/255, (horizontal+vertical)/510)


class Candidates:
    def __init__(self, records, ids, preprocessing, include_fixed):
        self.records = records
        self.ids = ids
        self.preprocessing = preprocessing
        self.slots = set(range(36) if include_fixed else NOVEL)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, offset):
        index = int(self.ids[offset])
        record = self.records[index]
        try:
            image = aligned(record)
            luma = np.asarray(image.convert('L'), dtype=np.int16)
            descriptors, views = [], []
            for slot, quality in enumerate(QUALITIES):
                view, length = compress(image, quality)
                descriptors.append(describe(luma, view, length, slot))
                if slot in self.slots:
                    views.append(self.preprocessing(view))
            return index, np.asarray(descriptors, dtype='float32'), torch.stack(views), None
        except (OSError, ValueError, AssertionError) as error:
            return index, None, None, f'{type(error).__name__}: {error}'


def collate(items):
    return items


def loader(records, ids, adapter, include_fixed=False, workers=None):
    return DataLoader(Candidates(records, ids, adapter.tf, include_fixed), batch_size=8, collate_fn=collate,
                      num_workers=CFG['quality_workers'] if workers is None else workers)


def frozen_adapter(detector, folder):
    scripts = Path(CFG['r17'])/'scripts'
    verified(scripts/'gen_adapter.py', metadata(scripts.parent/'code_lock.json')['files']['scripts/gen_adapter.py'])
    sys.path.append(str(scripts))
    from gen_adapter import Adapter
    adapter = Adapter(detector)
    contract = verified(folder/'contract.json', metadata(folder/'completion.json')['contract_sha256'])
    recorded = metadata(contract)
    branches = recorded.get('branches', ['x', *(f'J{quality}' for quality in recorded.get('qualities', []))])
    assert branches[0] == 'x'
    assert [branches[slot] for slot in OLD_SLOTS[1:]] == [f'J{QUALITIES[index]}' for index in FIXED]
    for key in ('transform', 'checkpoint_sha256'):
        assert adapter.contract[key] == recorded[key], detector
    assert recorded['jpeg'] == JPEG and recorded['Pillow'] == pillow_version and recorded['libjpeg'] == features.version('jpg')
    return adapter


def forward_selected(detector, adapter, jobs):
    output = {}
    limit = CFG['inference_batch'][detector]
    for offset in range(0, len(jobs), limit):
        batch = jobs[offset:offset+limit]
        images = torch.stack([value for _, _, value in batch]).to('cuda:0')
        with torch.inference_mode():
            _, vectors = adapter.forward(images)
        values = vectors.cpu().numpy()
        assert np.isfinite(values).all()
        output.update(((index, slot), vector) for (index, slot, _), vector in zip(batch, values))
    return output


def configure_torch():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
