"""Draw training-grid tables from the frozen experiment records."""

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT.parent / 'R25_AIGIBench_R21_frozen_20261129/scripts/table_style.py'
spec = spec_from_file_location('training_grid_table_style', STYLE)
style = module_from_spec(spec)
spec.loader.exec_module(style)
style.WIDTH = 1160
system_font = style.font


def font(size, bold):
    file = Path('C:/Windows/Fonts') / ('msyhbd.ttc' if bold else 'msyh.ttc')
    return ImageFont.truetype(str(file), size * style.SCALE) if file.is_file() else system_font(size, bold)


style.font = font


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def render(file, title, subtitle, records, start_key):
    image = style.blank(style.WIDTH, 342)
    canvas = ImageDraw.Draw(image)
    style.label(canvas, 22, 27, title, 26, bold=True)
    style.label(canvas, 22, 57, subtitle, 16, color=style.MUTED)
    columns = (34, 254, 510, 680)
    names = ('鉴伪器', '“明显变化”的 d', '训练起点 Qtrain', '训练时固定的八档 JPEG 质量')
    style.band(canvas, 79, 121, '#e4ebf3')
    for position, name in zip(columns, names):
        style.label(canvas, position, 100, name, 18, bold=True)
    for row, (detector, name) in enumerate(style.DETECTORS):
        record = records[detector]
        quality, grid, d = record[start_key], record['qualities'], record['d']
        assert grid == [1 + ((quality - 1) * (7 - i) + 3) // 7 for i in range(8)]
        assert len(set(grid)) == 8
        fields = (name, f'{d:.4f}'.rstrip('0').ljust(4, '0') + f'（{100*d:g} 个百分点）',
                  f'Q{quality}', '、'.join(map(str, grid)))
        top = 121 + 42 * row
        style.band(canvas, top, top + 42, style.WHITE if row % 2 == 0 else '#f7f9fc')
        style.band(canvas, top + 41, top + 42, '#d6e0eb')
        for position, value in zip(columns, fields):
            style.label(canvas, position, top + 21, value, 18, bold=position == columns[0])
    file.parent.mkdir(exist_ok=True)
    image.save(file, optimize=True)
    with Image.open(file) as saved:
        assert saved.size == image.size
        saved.verify()
    print(file)


def render_r36():
    selected = read_json(ROOT / 'development_freeze.json')
    assert selected['status'] == 'FROZEN'
    grids = read_json(ROOT / 'selection_freeze.json')['detectors']
    for arm, title in (('d09', 'R36 共同 d=0.09 的训练八档'),
                       ('larger_d', 'R36 各鉴伪器独立增大 d 的训练八档')):
        records = {detector: grids[detector][choices[arm]]
                   for detector, choices in selected['chosen'].items()}
        assert all((record['d'] == .09 if arm == 'd09' else record['d'] > .09)
                   for record in records.values())
        render(ROOT / 'training_quality_tables' / f'R36_{arm}_training_qualities.png',
               title, '训练固定八档 · 验证与外测用干净图逐图二分', records, 'initial_quality')


def render_r29():
    root = ROOT.with_name('R29_jpeg_probability_crossing_20261202')
    frozen = read_json(root / 'selection_freeze.json')
    assert frozen['status'] == 'FROZEN'
    render(root / 'figures' / 'R29_training_qualities.png',
           'R29 自适应八档的训练配置', '训练和验证固定八档 · 外测逐图二分',
           frozen['selection'], 'q')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=('r29', 'r36'), default='r36')
    if parser.parse_args().run == 'r29':
        render_r29()
    else:
        render_r36()
