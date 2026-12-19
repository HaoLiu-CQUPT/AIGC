"""Frozen detector geometry, then optional training view, then independent JPEG."""

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torchvision.transforms import Compose

from r07_common import CFG
from shared import Forwarder


GEOMETRY = {
    'dda': ('CenterCrop',),
    'univfd': ('CenterCrop',),
    'rine4': ('CenterCrop',),
    'fatformer': ('Resize', 'CenterCrop'),
    'c2pclip': ('Lambda', 'CenterCrop'),
}


def raw_image(record, detector, archives=None):
    raw = (archives.get(record['archive']).read(record['member']) if archives is not None
           else Path(record['source_path']).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == record['file_sha256'], record['id']
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image) if detector == 'dda' else image
        return image.convert('RGB')


def mild_view(image, content_group):
    cfg = CFG['augmentation']
    digest = hashlib.sha256(f"{cfg['seed']}:{content_group}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    if rng.random() < cfg['resize_probability']:
        original_size = image.size
        scale = rng.uniform(*cfg['resize_scale'])
        reduced = tuple(round(length*scale) for length in original_size)
        image = image.resize(reduced, Image.Resampling.BICUBIC).resize(original_size, Image.Resampling.BICUBIC)
    if rng.random() < cfg['color_probability']:
        for kind in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = kind(image).enhance(rng.uniform(*cfg['color_factor']))
    if rng.random() < cfg['blur_probability']:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(*cfg['blur_radius'])))
    return image


class NativeForwarder(Forwarder):
    def __init__(self, detector, folder):
        super().__init__(detector, folder)
        self.detector = detector
        self.native = self.adapter.tf
        transforms = list(self.native.transforms)
        before = GEOMETRY[detector]
        assert tuple(type(step).__name__ for step in transforms) == (*before,'ToTensor','Normalize'), self.native
        if 'Lambda' in before:
            assert transforms[0].lambd.__name__ == 'tile_small'
        self.geometry = Compose(transforms[:len(before)])
        self.adapter.tf = Compose(transforms[len(before):])
        self.preprocess = dict(geometry=[repr(x) for x in transforms[:len(before)]],
                               tensor_tail=[repr(x) for x in transforms[len(before):]],
                               direction='exif_upright' if detector=='dda' else 'native',
                               project_center_crop=False, detector_preprocessing_jpeg=False)

    def process(self, record, archives=None, verify_split=False):
        native = raw_image(record, self.detector, archives)
        prepared = self.geometry(native)
        assert isinstance(prepared, Image.Image) and prepared.mode=='RGB'
        if verify_split:
            assert torch.equal(self.adapter.tf(prepared), self.native(native))
        return prepared

    def load(self, records, indices):
        def item(index):
            record = records[index]
            try:
                return index,self.process(record),None
            except (OSError,ValueError) as error:
                return index,None,dict(index=int(index),id=record['id'],error=repr(error))
        return list(self.workers.map(item,indices))
