import hashlib
import io
import sys
import time

import numpy as np
from PIL import Image, ImageOps, features, __version__ as pillow_version
import torch
from torch.utils.data import DataLoader

from gen_adapter import Adapter
from inputs import dataset_rows, residual_folder, verified
from r07_common import CFG, ROOT, dump, lock, sha
from sources import read


def encoded_residual(source, decoded):
    delta = source - np.asarray(decoded, dtype=np.int16)
    # Map signed [-255, 255] to detector-compatible RGB. Zero maps to 128.
    return Image.fromarray(((delta + 256)//2).astype(np.uint8))


class ResidualImages:
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        try:
            if sha(row['source_path']) != row['file_sha256']:
                raise ValueError('source file SHA256 changed')
            with Image.open(row['source_path']) as image:
                rgb = ImageOps.exif_transpose(image).convert('RGB')
            left, top = row['crop_left'], row['crop_top']
            x = rgb.crop((left,top,left+row['aligned_width'],top+row['aligned_height']))
            if hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest() != row['aligned_pixel_sha256']:
                raise ValueError('aligned RGB SHA256 changed')
            source = np.asarray(x,dtype=np.int16)
            output = []
            for quality in CFG['relative_low_qualities']:
                with io.BytesIO() as buffer:
                    x.save(buffer,'JPEG',quality=quality,subsampling=2,optimize=False,progressive=False)
                    buffer.seek(0)
                    with Image.open(buffer) as image:
                        residual = encoded_residual(source,image.convert('RGB'))
                output.append(self.transform(residual))
            return index, output, None
        except (OSError, ValueError) as error:
            return index, [], str(error)


def collate(items):
    return items


def extract(detector, dataset):
    if dataset != 'dda_validation':
        assert read(ROOT/'development_freeze.json')['status']=='FROZEN'
    records, mask, original_folder = dataset_rows(detector,dataset)
    indices = np.flatnonzero(mask)
    out = residual_folder(detector,dataset)
    out.mkdir(parents=True,exist_ok=True)
    dim = CFG['detectors'][detector]
    adapter = Adapter(detector)
    detector_receipt = read(ROOT/'preflight.json')['detectors'][detector]
    receipt = detector_receipt['datasets'][dataset]
    original_contract = read(verified(original_folder/'contract.json',detector_receipt['contract_sha256']))
    assert all(original_contract[key]==adapter.contract[key] for key in ('checkpoint_sha256','transform','dimension'))
    contract = dict(adapter.contract, detector=detector, dataset=dataset,
                    manifest_sha256=receipt['manifest_sha256'], Pillow=pillow_version,
                    libjpeg=features.version('jpg'), jpeg=CFG['jpeg'], qualities=CFG['relative_low_qualities'],
                    encoding='floor((int16(original)-int16(decoded_jpeg)+256)/2) as RGB uint8')
    contract_path = out/'contract.json'
    if contract_path.exists():
        assert read(contract_path)==contract
    else:
        dump(contract_path,contract)
    path = out/'features.npy'
    h = np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',
                                  shape=(len(records),8,dim))
    assert h.shape==(len(records),8,dim)
    valid = np.zeros(len(records),bool)
    losses = []
    start = time.monotonic()
    replay = None
    for offset in range(0,len(indices),512):
        ids = indices[offset:offset+512]
        marker = out/f'shard_{offset//512:05d}.json'
        if marker.is_file():
            previous = read(marker)
            assert previous['sha256']==hashlib.sha256(h[ids].tobytes()).hexdigest()
            losses.extend(previous['failures'])
        else:
            h[ids] = np.nan
            batch_rows = [records[i] for i in ids]
            loader = DataLoader(ResidualImages(batch_rows,adapter.tf),batch_size=4,num_workers=4,collate_fn=collate)
            errors = []
            for batch in loader:
                items = []
                for local, views, error in batch:
                    index = int(ids[local])
                    if error is not None:
                        errors.append(dict(index=index,id=records[index]['id'],error=error))
                    items.extend((index,slot,value) for slot,value in enumerate(views))
                limit = CFG['inference_batch'][detector]
                for begin in range(0,len(items),limit):
                    group = items[begin:begin+limit]
                    image = torch.stack([value for _,_,value in group]).to('cuda:0')
                    with torch.inference_mode():
                        score, result = adapter.forward(image)
                        if replay is None:
                            expected = result.clone()
                            _, again = adapter.forward(image)
                            assert torch.equal(expected,again)
                            replay = True
                    assert score.shape == (len(group),) and torch.isfinite(result).all()
                    for (index,slot,_),vector in zip(group,result.cpu().numpy()):
                        h[index,slot] = vector
            h.flush()
            losses.extend(errors)
            dump(marker,dict(sha256=hashlib.sha256(h[ids].tobytes()).hexdigest(),failures=errors))
        valid[ids] = np.isfinite(h[ids]).all(axis=(1,2))
        progress = dict(detector=detector,dataset=dataset,done=offset+len(ids),total=len(indices),
                        failures=len(losses),seconds=time.monotonic()-start)
        dump(out/'progress.json',progress)
        print('RESIDUAL_FEATURES',detector,dataset,progress['done'],len(indices),len(losses),flush=True)
    adapter.assert_unchanged()
    assert int(valid.sum())+len(losses)==len(indices)
    np.save(out/'valid.npy',valid)
    dump(out/'completion.json',dict(status='COMPLETE',manifest_sha256=receipt['manifest_sha256'],
                                    extracted=int(valid.sum()),expected=len(indices),failures=losses,
                                    features_sha256=sha(path),valid_sha256=sha(out/'valid.npy'),
                                    contract_sha256=sha(contract_path), detector_unchanged=True))


if __name__=='__main__':
    lock()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    extract(*sys.argv[1:])
