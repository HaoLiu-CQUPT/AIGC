"""Combine actual training records and the matched inference timing probes."""

import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT.parent
OUT = ROOT / 'timing_six_paths_20261213'
DETECTORS = {'dda', 'univfd', 'rine4', 'fatformer', 'c2pclip'}
METHODS = (
    ('baseline', '原图原分类头（Baseline）'),
    ('r05', 'R05 完整框架'),
    ('r21_fixed', 'R21 固定八档'),
    ('r21_feature_first', 'R21 先提特征再选八档'),
    ('r29_adaptive', 'R29 自适应八档（二分选档）'),
    ('r29_fixed', 'R29 固定使用训练八档'),
)


def training(run):
    path = next(RESULTS.glob(run + '_*')) / 'training_details.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def summarize():
    r05 = [row for row in training('R05') if row['size'] == '50000'
           and row['detector'] in {'dda', 'univfd', 'rine4'}]
    r05 += [row for row in training('R08') if row['variant'] == 'r05_legacy_bce']
    r21 = training('R21')
    train = {
        'r05': r05,
        'r21_fixed': [row for row in r21 if row['variant'] == 'fixed'],
        'r21_feature_first': [row for row in r21 if row['variant'] == 'feature_first'],
        'r29_adaptive': training('R29'),
    }
    for method, rows in train.items():
        assert len(rows) == 15
        assert {(row['detector'], row['seed']) for row in rows} == {
            (detector, seed) for detector in DETECTORS for seed in ('20261014', '20261015', '20261016')
        }, method
        assert all(int(row['train_images']) == 50000 for row in rows)
    logs = [json.loads((OUT / f'{detector}.json').read_text()) for detector in sorted(DETECTORS)]
    assert all(log['status'] == 'COMPLETE' and log['images'] == 100
               and '4090' in log['device'] and not log['setup_and_decode_included'] for log in logs)
    count = sum(log['images'] for log in logs)

    summary = []
    for method, label in METHODS:
        parts = [log['measurements'][method] for log in logs]
        runtime = sum(part['seconds'] for part in parts)
        hits = sum(part['detector_forwards'] for part in parts) / count
        vae = sum(part['vae_reconstructions'] for part in parts) / count
        duration = [float(row['seconds']) for row in train.get(method, [])]
        summary.append(dict(
            method=method, label=label, training_jobs=len(duration),
            training_hours=sum(duration)/3600 if duration else None,
            training_mean_minutes=mean(duration)/60 if duration else None,
            timing_images=count, test_seconds=runtime, test_ms_per_image=1000*runtime/count,
            detector_forwards_per_image=hits, vae_reconstructions_per_image=vae,
        ))
    (OUT / 'timing_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding='utf-8')
    for row in summary:
        print(row['method'], row['training_hours'], row['training_mean_minutes'],
              f"{row['test_seconds']:.2f}", f"{row['test_ms_per_image']:.2f}")
    return summary


def render(rows):
    style_path = RESULTS / 'R25_AIGIBench_R21_frozen_20261129/scripts/table_style.py'
    spec = spec_from_file_location('timing_style', style_path)
    style = module_from_spec(spec)
    spec.loader.exec_module(style)
    style.WIDTH = 1270
    system_font = style.font

    def font(size, bold):
        path = Path('C:/Windows/Fonts') / ('msyhbd.ttc' if bold else 'msyh.ttc')
        return ImageFont.truetype(str(path), size * style.SCALE) if path.is_file() else system_font(size, bold)

    style.font = font
    image = style.blank(style.WIDTH, 422)
    canvas = ImageDraw.Draw(image)
    style.label(canvas, 22, 26, '六条方法的训练与推理耗时', 28, bold=True)
    style.label(canvas, 22, 59, '训练为已完成任务的记录 · 推理用同一批 100 张图，在五个鉴伪器上计时',
                17, color=style.MUTED)
    positions = (34, 480, 695, 900, 1090)
    headers = ('方法', '15 次训练累计', '平均单次训练', '500 次推理累计', '批处理平均')
    style.band(canvas, 79, 120, '#dce8f5')
    for position, header in zip(positions, headers):
        style.label(canvas, position, 99, header, 19, bold=True)
    for i, row in enumerate(rows):
        top = 120 + i*41
        style.band(canvas, top, top+41, '#f7f9fc' if i % 2 == 0 else '#e7eff9')
        if row['method'] == 'baseline':
            training_cells = ('本轮未重训', '—')
        elif row['method'] == 'r29_fixed':
            training_cells = ('复用 R29 权重', '—')
        else:
            training_cells = (f"{row['training_hours']:.2f} 小时", f"{row['training_mean_minutes']:.2f} 分钟")
        values = (row['label'], *training_cells,
                  f"{row['test_seconds']:.2f} 秒", f"{row['test_ms_per_image']:.2f} 毫秒/张")
        for position, value in zip(positions, values):
            style.label(canvas, position, top+20, value, 18, bold=position == 34)
    style.band(canvas, 365, 366, '#b1c3d8')
    style.label(canvas, 22, 382, '训练计时从已有冻结特征开始，含逐轮验证。累计为任务耗时之和。',
                16, color=style.MUTED)
    style.label(canvas, 22, 404, 'RTX 4090 推理计时从图像解码和模型加载完成后开始，含 JPEG、模型前向及各方法所需的 VAE 重建。',
                16, color=style.MUTED)
    path = OUT / 'six_method_training_inference_time.png'
    image.save(path, optimize=True)
    with Image.open(path) as saved:
        assert saved.size == image.size
        saved.verify()


if __name__ == '__main__':
    render(summarize())
