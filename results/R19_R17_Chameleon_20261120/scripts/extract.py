"""Extract the aligned original, 8 JPEG, and 8 residual features in one decode pass."""
from collections import defaultdict
import hashlib
import io
import sys
import time

from r07_common import CFG, ROOT, dump, lock, sha
from gen_adapter import Adapter
from inputs import part_dir, read, records, shard_ranges

import numpy as np
from PIL import Image, ImageOps, features, __version__ as pillow_version
import torch
from torch.utils.data import DataLoader


class Images:
    def __init__(self, rows, transform, exif_native):
        self.rows = rows
        self.transform = transform
        self.exif_native = exif_native

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        try:
            with open(row['source_path'],'rb') as file:
                binary = file.read()
            if hashlib.sha256(binary).hexdigest()!=row['file_sha256']:
                raise ValueError('input hash does not match audit')
            with Image.open(io.BytesIO(binary)) as im:
                native = im.convert('RGB')
                oriented = ImageOps.exif_transpose(im).convert('RGB')
            l,t = row['crop_left'],row['crop_top']
            x = oriented.crop((l,t,l+row['aligned_width'],t+row['aligned_height']))
            if hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()!=row['aligned_pixel_sha256']:
                raise ValueError('aligned RGB hash does not match audit')
            source = np.asarray(x,dtype=np.int16)
            jpeg, residual = [], []
            for quality in CFG['relative_low_qualities']:
                with io.BytesIO() as buffer:
                    x.save(buffer,'JPEG',quality=quality,subsampling=2,optimize=False,progressive=False)
                    buffer.seek(0)
                    with Image.open(buffer) as decoded:
                        rgb = decoded.convert('RGB')
                delta = source-np.asarray(rgb,dtype=np.int16)
                jpeg.append(self.transform(rgb))
                residual.append(self.transform(Image.fromarray(((delta+256)//2).astype(np.uint8))))
            views = [self.transform(x),*jpeg,*residual]
            if x.size==native.size and oriented.tobytes()==native.tobytes():
                return index,views,None
            original = oriented if self.exif_native else native
            views.append(self.transform(original))
            return index,views,None
        except (OSError,ValueError,Image.DecompressionBombError) as error:
            return index,[],str(error)


def collate(items):
    return items


def extract(detector, shard):
    lock()
    assert read(ROOT/'development_freeze.json')['status']=='FROZEN'
    manifest = records()
    start,end = shard_ranges(len(manifest))[shard]
    rows = manifest[start:end]
    out = part_dir(detector,shard)
    out.mkdir(parents=True,exist_ok=True)
    dim = CFG['detectors'][detector]
    adapter = Adapter(detector)
    contract = dict(adapter.contract,jpeg=CFG['jpeg'],qualities=CFG['relative_low_qualities'],
                    Pillow=pillow_version,libjpeg=features.version('jpg'))
    dump(out/'contract.json',contract)
    data = np.lib.format.open_memmap(out/'features.npy',mode='w+',dtype='float32',shape=(len(rows),17,dim))
    score = np.full((len(rows),2),np.nan,np.float32)
    data[:] = np.nan
    errors = []
    loader = DataLoader(Images(rows,adapter.tf,detector=='dda'),batch_size=4,num_workers=4,collate_fn=collate)
    clock = time.monotonic()
    replay = False
    valid = np.zeros(len(rows),bool)
    for step,batch in enumerate(loader):
        buckets = defaultdict(list)
        reused = []
        for i,views,error in batch:
            if error is not None:
                errors.append(dict(index=start+i,id=rows[i]['id'],error=error))
                continue
            if len(views)==17:
                reused.append(i)
            for slot, image in enumerate(views):
                buckets[tuple(image.shape)].append((i,slot,image))
            valid[i] = True
        for group in buckets.values():
            limit = CFG['inference_batch'][detector]
            for begin in range(0,len(group),limit):
                selected = group[begin:begin+limit]
                inp = torch.stack([tensor for _,_,tensor in selected]).cuda()
                with torch.inference_mode():
                    pred,result = adapter.forward(inp)
                    if not replay:
                        first = result.clone()
                        assert torch.equal(first,adapter.forward(inp)[1])
                        replay = True
                for (i,slot,_),vector,value in zip(selected,result.cpu().numpy(),pred.cpu().numpy()):
                    if slot<17:
                        data[i,slot] = vector
                    if slot in (0,17):
                        score[i,int(slot==17)] = value
        score[reused,1] = score[reused,0]
        if (step+1)%64==0 or step+1==len(loader):
            done = min((step+1)*4,len(rows))
            dump(out/'progress.json',dict(detector=detector,shard=shard,start=start,end=end,done=done,
                                         failures=len(errors),seconds=time.monotonic()-clock))
            print('FEATURES',detector,shard,done,len(rows),len(errors),flush=True)
    adapter.assert_unchanged()
    assert valid.sum()+len(errors)==len(rows) and np.isfinite(data[valid]).all() and np.isfinite(score[valid]).all()
    data.flush()
    np.save(out/'logits.npy',score)
    np.save(out/'valid.npy',valid)
    local_files = ('features.npy','logits.npy','valid.npy','contract.json')
    dump(out/'completion.json',dict(status='COMPLETE',detector=detector,start=start,end=end,valid=int(valid.sum()),
                                    manifest_sha256=read(ROOT/'audit_lock.json')['manifest_sha256'],
                                    failures=errors,detector_unchanged=True,
                                    files={name:sha(out/name) for name in local_files},
                                    seconds=time.monotonic()-clock))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    extract(sys.argv[1],int(sys.argv[2]))
