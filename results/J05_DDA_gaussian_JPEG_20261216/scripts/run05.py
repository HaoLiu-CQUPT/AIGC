"""DDA development-only Gaussian/JPEG paired response."""
from pathlib import Path
import sys, os, time, subprocess, traceback, hashlib, json

OUT = Path(__file__).resolve().parents[1]
UP = OUT.with_name('R37_R29_per_detector_d_20261214')
sys.path.insert(0, str(UP/'scripts'))
from r07_common import CFG, verified, metadata, sha, dump, utc
from shared import DA, dataset_inputs, sigmoid
from data import configure_torch, frozen_adapter, compress, aligned
from report import development_baselines, ALIGNED, NATIVE, OLD
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

DETS = dict(univfd='UnivFD', rine4='RINE', dda='DDA', fatformer='FatFormer', c2pclip='C2P-CLIP')
QS = [0, *range(95, 39, -5)]
for filename, checksum in metadata(OUT/'code_lock.json')['files'].items():
    verified(OUT/filename, checksum)


def filtered(x):
    a = np.asarray(x, dtype=np.float32)
    g = gaussian_filter(a, sigma=(1., 1., 0.), truncate=3., mode='mirror')
    return Image.fromarray(np.clip(np.rint(g), 0, 255).astype('uint8'))


class Views:
    def __init__(self, rows, tf):
        self.rows = rows
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        try:
            g = filtered(aligned(self.rows[i]))
            return i, torch.stack([self.tf(g if not q else compress(g, q)[0]) for q in QS])
        except Exception as exc:
            raise RuntimeError((i, self.rows[i]['id'])) from exc


def worker(d):
    configure_torch()
    torch.set_num_threads(1)
    start = time.monotonic()
    records, valid, _, folder, receipt = dataset_inputs(d, DA)
    ids = np.flatnonzero([r['role'] == 'validation' for r in records])
    assert len(ids) == 5000 and valid[ids].all()
    rows = [records[i] for i in ids]
    y = np.array([r['label'] for r in rows], dtype=int)
    groups = np.array([str(r['content_group']) for r in rows])
    keys = np.array([r['id'] for r in rows])
    assert len(set(keys)) == 5000 and len(set(groups)) == 2500
    assert sorted(groups[y == 0]) == sorted(groups[y == 1])
    assert set(r['group'] for r in rows if r['label']) == {'SD2.1'}
    paired = sorted((r['id'], r['aligned_pixel_sha256'], r['label'], r['content_group']) for r in rows)
    fingerprint = hashlib.sha256(json.dumps(paired).encode()).hexdigest()
    refs = development_baselines(d, records, ids, y)
    old = np.stack([refs[OLD, s] for s in CFG['seeds']])
    contract = metadata(folder/'contract.json')
    branches = contract.get('branches', ['x']+['J'+str(q) for q in contract.get('qualities', [])])
    assert branches[:13] == ['x']+['J'+str(q) for q in QS[1:]]
    raw = np.load(verified(folder/'logits.npy', metadata(folder/'completion.json')['logits_sha256']), mmap_mode='r')[ids,:13]
    np.testing.assert_allclose(raw[:,0], refs[ALIGNED,0], atol=.002, rtol=.0002)
    model = frozen_adapter(d, folder)
    batch = 32 if d == 'fatformer' else 64
    z = np.empty_like(raw)
    with torch.inference_mode():
        check = [0, 2499, 4999]
        ims = [aligned(rows[i]) for i in check]
        inp = torch.stack([model.tf(x if not q else compress(x,q)[0]) for x in ims for q in QS])
        replay = torch.cat([model.forward(b.cuda())[0] for b in inp.split(batch)]).cpu().numpy().reshape(len(check),-1)
        np.testing.assert_allclose(replay, raw[check], atol=.002, rtol=.0002)
        err = float(np.max(np.abs(replay-raw[check])))
        print(utc(), d, 'replay', err, flush=True)
        feed = torch.utils.data.DataLoader(Views(rows,model.tf),batch_size=8,num_workers=4,
                    pin_memory=True,prefetch_factor=2,multiprocessing_context='fork')
        done = 0
        for idx, views in feed:
            assert idx.tolist() == list(range(done, done+len(idx)))
            x = views.flatten(0,1).to('cuda:0',non_blocking=True)
            z[done:done+len(idx)] = torch.cat([model.forward(b)[0] for b in x.split(batch)]).cpu().numpy().reshape(len(idx),-1)
            done += len(idx)
            if done % 200 == 0:
                print(utc(), d, done, round(time.monotonic()-start,1), flush=True)
    model.assert_unchanged()
    assert done == 5000 and all(np.isfinite(a).all() for a in [raw,z,old,refs[NATIVE,0]])
    path = OUT/(d+'.npz')
    np.savez_compressed(path, id=keys, group=groups, y=y, raw=raw, blur=z, native=refs[NATIVE,0], old=old, q=QS, seeds=CFG['seeds'])
    dump(OUT/(d+'.json'),dict(sha256=sha(path), manifest=receipt['manifest_sha256'], paired=fingerprint,
         N=done, excluded=0, replay_max_abs=err, seconds=time.monotonic()-start, unchanged=True, utc=utc()))


def free(g):
    cmd = ['nvidia-smi','-i',str(g),'--format=csv,noheader,nounits']
    return (not subprocess.check_output(cmd+['--query-compute-apps=pid']).strip()
            and int(subprocess.check_output(cmd+['--query-gpu=memory.free'])) >= 35000)


def main():
    active, failed = {}, {}
    pending = [d for d in DETS if not (OUT/(d+'.json')).exists()]
    start = utc()
    while pending or active:
        for g,(d,proc) in list(active.items()):
            if proc.poll() is not None:
                del active[g]
                if proc.returncode or not (OUT/(d+'.json')).exists():
                    failed[d] = proc.returncode
        for g in [4,3,6,5,7,1]:
            if not pending or failed:
                break
            if g in active or not free(g):
                continue
            d = pending.pop(0)
            with (OUT/'logs'/(d+'.log')).open('ab') as log:
                proc = subprocess.Popen([sys.executable,'-u',__file__,d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),
                                        stdout=log,stderr=subprocess.STDOUT)
            active[g] = (d,proc)
        dump(OUT/'status.json',dict(start=start,utc=utc(),pending=pending,active={g:(d,p.pid) for g,(d,p) in active.items()},failed=failed))
        if failed and not active:
            raise RuntimeError(failed)
        if active or pending:
            time.sleep(10)
    subprocess.run([sys.executable,'-u',str(OUT/'scripts/report05.py')],check=True)
    dump(OUT/'finished.json',dict(start=start,utc=utc(),detectors=list(DETS),n=5000,excluded=0))


if __name__ == '__main__':
    if len(sys.argv)>1:
        worker(sys.argv[1])
    else:
        try:
            main()
        except Exception:
            dump(OUT/'failure.json',dict(utc=utc(),traceback=traceback.format_exc()))
            raise
