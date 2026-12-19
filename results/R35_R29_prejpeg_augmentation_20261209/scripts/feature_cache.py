"""Resumable R35 training banks and the shared clean adaptive validation bank."""

from pathlib import Path
import sys
import time

from r07_common import CFG, ROOT, dump, metadata, sha, verified
from native_jpeg import NativeForwarder, mild_view
from crossing import bracket_search, qualities
from data import scaler_for, transform

import numpy as np

R29 = Path(CFG['r29'])
sys.path.append(str(R29/'scripts'))
verify = metadata(R29/'code_lock.json')['files']
verified(R29/'scripts/evaluate.py',verify['scripts/evaluate.py'])
from evaluate import Search


def pilot_for(detector):
    path = ROOT/'pilot'/detector/'result.json'
    receipt = metadata(path)
    assert receipt['status']=='COMPLETE' and receipt['detector']==detector
    verified(path.with_name('curves.npz'), receipt['curves_sha256'])
    return receipt, sha(path)


def extract(engine, images, pilot, adaptive):
    raw, original = engine.forward((image,0) for image in images)
    if adaptive:
        search = Search(engine, images, raw)
        found = bracket_search(len(images),search.differences,pilot['d'],CFG['search_anchors'])
        selected = qualities(np.where(found>0,found,pilot['initial_quality']))
        response = search.selected(selected)
        probes, forwards = search.probes, search.forwards
    else:
        selected = np.broadcast_to(np.asarray(pilot['qualities'],dtype='uint8'),(len(images),8))
        _, vectors = engine.forward((image,int(q)) for image,row in zip(images,selected) for q in row)
        response = vectors.reshape(len(images),8,-1)
        found = np.full(len(images),pilot['initial_quality'])
        probes = np.zeros(len(images),dtype='uint8')
        forwards = np.full(len(images),8,dtype='uint8')
    return original,response,dict(native_logit=raw,q=selected,start=found.astype('uint8'),probes=probes,
                                   jpeg_forwards=forwards)


def prepare(detector, records, ids, folder, receipt, split):
    pilot, signature = pilot_for(detector)
    assert receipt['manifest_sha256']==pilot['manifest_sha256']
    adaptive, augmented = split=='validation_adaptive',split=='train_mild'
    assert all(records[i]['role']==('validation' if adaptive else 'train') for i in ids)
    out = ROOT/'development_cache'/detector/split
    out.mkdir(parents=True,exist_ok=True)
    checkpoint, archive = out/'completion.json',out/'features.npy'
    audit, progress = out/'audit.npy',out/'progress.json'
    manifest = dict(split=split, detector=detector, manifest_sha256=receipt['manifest_sha256'],
                    selection_sha256=signature, rows=len(ids), augmented=augmented, adaptive=adaptive)
    if checkpoint.exists():
        saved = metadata(checkpoint)
        assert all(saved[k]==v for k,v in manifest.items())
        return np.load(verified(archive,saved['features_sha256']),mmap_mode='r'), np.load(
            verified(audit,saved['audit_sha256']),mmap_mode='r'), saved
    completed = 0
    seconds = 0.
    if progress.exists():
        saved = metadata(progress)
        assert all(saved[k]==v for k,v in manifest.items())
        completed, seconds = saved['done'],saved['elapsed_seconds']
        assert archive.exists() and audit.exists()
    tick = time.monotonic()
    shape = (len(ids),9,CFG['detectors'][detector])
    dtype = [('index','int64'),('native_logit','float32'),('q','uint8',(8,)),('start','uint8'),
             ('probes','uint8'),('jpeg_forwards','uint8')]
    result = np.lib.format.open_memmap(archive,mode='r+' if completed else 'w+',dtype='float32',shape=shape)
    records_out = np.lib.format.open_memmap(audit,mode='r+' if completed else 'w+',dtype=dtype,shape=(len(ids),))
    assert result.shape==shape and np.array_equal(records_out['index'][:completed],ids[:completed])
    engine = NativeForwarder(detector,folder)
    scaler = scaler_for(detector)
    stride = CFG['shard_rows']
    for begin in range(completed,len(ids),stride):
        end = min(begin+stride,len(ids))
        for offset in range(begin,end,CFG['online_batch']):
            last = min(offset+CFG['online_batch'],end)
            batch = engine.load(records,ids[offset:last])
            errors = [err for _,_,err in batch if err is not None]
            if errors:
                dump(out/'failure.json',dict(errors=errors))
                raise RuntimeError(f'Locked DDA images could not be decoded in {detector}/{split}')
            images = [mild_view(image,records[i]['content_group']) if augmented else image for i,image,_ in batch]
            baseline,response,details = extract(engine,images,pilot,adaptive)
            features = transform(scaler,np.concatenate((baseline[:,None],response),axis=1))
            assert np.isfinite(features).all()
            result[offset:last] = features
            records_out['index'][offset:last] = ids[offset:last]
            for name,values in details.items():
                records_out[name][offset:last] = values
        result.flush()
        records_out.flush()
        dump(progress,dict(**manifest,done=end,elapsed_seconds=seconds+time.monotonic()-tick))
    engine.close()
    assert np.all(np.diff(records_out['q'].astype('int16'),axis=1)<0)
    if not adaptive:
        assert np.all(records_out['q']==pilot['qualities'])
    saved = dict(**manifest,qualities=pilot['qualities'],d=pilot['d'],preprocessing=engine.preprocess,
                 fallback_images=int((records_out['start']==0).sum()), jpeg_forwards=int(records_out['jpeg_forwards'].sum()),
                 elapsed_seconds=seconds+time.monotonic()-tick,
                 features_sha256=sha(archive),audit_sha256=sha(audit))
    dump(checkpoint,saved)
    return result,records_out,saved
