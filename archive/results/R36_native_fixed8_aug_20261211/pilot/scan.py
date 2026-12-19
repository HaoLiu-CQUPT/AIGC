"""Scan all 200 clean native views from R35. No external scores or training."""
from pathlib import Path
import hashlib
import json
import runpy
import numpy as np

out = Path(__file__).resolve().parent
source = out.parents[1] / 'R35_R29_prejpeg_augmentation_20261209'
qualities = runpy.run_path(str(source/'scripts/crossing.py'))['qualities']
thresholds = {
    'dda': [.10, .15, .20, .25, .30],
    'univfd': [.10, .15, .20, .25, .30],
    'rine4': [.10, .12, .15, .20, .25, .30],
    'fatformer': [.092, .095, .097, .0975, .0976, .09765, .0977, .10],
    'c2pclip': [.10, .11, .12, .14, .15],
}
def sigmoid(x):
    return np.exp(-np.logaddexp(0., -np.asarray(x, dtype=np.float64)))

def crossing(curves, d):
    hits = curves > d
    return np.where(hits.any(-1), 99-hits.argmax(-1), 0)

reference = None
weights = np.random.default_rng(20261211).multinomial(100, np.full(100, .01), 2000)
report = {}
lines = ['# R35 原生预处理下的固定八档候选', '',
         '仅完成选档预检。用同一批 100 个训练内容组、200 张干净图计算逐图判假概率绝对变化的均值。由 Q99 向 Q1 扫描，首次严格大于 d 时取 Q*。训练增强不参与扫描。', '',
         '按内容组有放回重抽 2,000 次，每次保留组内的真图和假图。有效率表示重抽后能排出八档的比例，同起点率表示重抽后仍得到原 Q* 的比例。两者均不代表鉴伪准确率。', '']
for detector, ds in thresholds.items():
    folder = source/'pilot'/detector
    meta = json.loads((folder/'result.json').read_text())
    archive = folder/'curves.npz'
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert meta['curves_sha256'] == digest
    a = np.load(archive)
    groups = meta['fit_groups'] + meta['audit_groups']
    assert len(set(groups)) == len(groups) == 100
    assert np.array_equal(a['label'], np.tile([0, 1], 100))
    identity = (groups, a['index'].tolist())
    assert reference is None or reference == identity
    reference = identity
    diff = abs(sigmoid(a['logits_q99_to_q1']) - sigmoid(a['original_logit'])[:, None])
    assert diff.shape == (200, 99) and np.isfinite(diff).all()
    m = diff.mean(0)
    boot = weights @ diff.reshape(100, 2, 99).mean(1) / 100
    lines += ['## '+detector, '', '| d | 首次越线 Q* | 越线前 M | 越线时 M | 固定八档 | 重抽有效率 | 重抽同起点率 | 备注 |',
              '|---:|---:|---:|---:|---|---:|---:|---|']
    rows, seen = [], {}
    for d in [.09] + ds:
        q = int(crossing(m, d))
        grid = qualities(q).tolist() if q >= 8 else []
        if grid:
            assert len(set(grid)) == 8 and grid[0] == q and grid[-1] == 1
        before = float(m[98-q]) if 0 < q < 99 else None
        current = float(m[99-q]) if q else None
        bs = crossing(boot, d)
        valid, same = float((bs>=8).mean()), float((bs==q).mean())
        note = '同预处理对照' if d == .09 else '无效' if q < 8 else f'同 d={seen[q]}' if q in seen else '候选'
        if q >= 8:
            seen.setdefault(q, d)
        rows.append(dict(d=d, Q_star=q, before=before, crossing=current, grid=grid,
                         bootstrap_valid=valid, bootstrap_same=same, note=note))
        prev = f'Q{q+1} {before:.5%}' if before is not None else '—'
        cur = f'Q{q} {current:.5%}' if current is not None else '—'
        grid_text = ', '.join(map(str, grid)) or '—'
        lines.append(f'| {d} | {q} | {prev} | {cur} | {grid_text} | {valid:.2%} | {same:.2%} | {note} |')
        print(detector, d, q, round(valid*100,2), round(same*100,2))
    lines.append('')
    report[detector] = dict(sha256=digest, mean_abs_change_Q99_to_Q1=m.tolist(), rows=rows)
(out/'quality_scan.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
(out/'quality_scan.md').write_text(chr(10).join(lines), encoding='utf-8')
