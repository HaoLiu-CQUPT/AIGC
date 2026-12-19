"""Render the six paired external comparisons in the project's table style."""

import argparse
import csv
from functools import lru_cache
import hashlib
import importlib.util
import json
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT.parent
OUTPUT = ROOT / 'five_method_tables'
STYLE_PATH = RESULTS / 'R25_AIGIBench_R21_frozen_20261129/scripts/table_style.py'
DATASETS = (
    ('a01', 'AIGCDetectBenchmark'),
    ('genimage', 'GenImage'),
    ('aiginow', 'AIGI-Now'),
    ('aigibench', 'AIGIBench'),
    ('synthbuster', 'Synthbuster'),
    ('chameleon', 'Chameleon'),
)
METHODS = (
    ('native_full', '原图原分类头（Baseline）'),
    ('crossing_adaptive_test', 'R29 自适应八档（二分选档）'),
    ('native_aug', 'R35 自适应八档（二分选档）+ 数据增强'),
    ('d09', 'R36 共同 d=0.09 + 数据增强'),
    ('larger_d', 'R36 各自增大 d + 数据增强'),
)
TABLE_HEIGHT = (len(METHODS) + 1) * 36
DETECTOR_CARD_HEIGHT = 46 + TABLE_HEIGHT + 12

spec = importlib.util.spec_from_file_location('scientific_table_style', STYLE_PATH)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
style.WIDTH = 1120
linux_font = style.font


@lru_cache(maxsize=None)
def font(size, bold):
    windows_font = Path('C:/Windows/Fonts') / ('msyhbd.ttc' if bold else 'msyh.ttc')
    if windows_font.is_file():
        return ImageFont.truetype(str(windows_font), size * style.SCALE)
    return linux_font(size, bold)


style.font = font


def read_verified(path, expected_digest):
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected_digest, path
    return payload.decode('utf-8')


def read_csv(path, expected_digest):
    return list(csv.DictReader(read_verified(path, expected_digest).splitlines()))


def draw_detector(name, values, chosen_d):
    image = style.blank(style.WIDTH, DETECTOR_CARD_HEIGHT)
    canvas = ImageDraw.Draw(image)
    style.label(canvas, 22, 23, name, 24, bold=True)
    style.label(canvas, style.WIDTH - 24, 23, '单位：%', 16, color=style.MUTED, anchor='rm')
    draw_table(canvas, 46, values, chosen_d)
    return image


def draw_table(canvas, top, values, chosen_d=None):
    style.band(canvas, top, top + 36, '#dce8f5')
    style.band(canvas, top + 35, top + 36, '#b1c3d8')
    positions = (571, 719, 867, 1015)
    style.label(canvas, 34, top + 17, '方法', 20, bold=True)
    for position, metric in zip(positions, style.METRICS):
        style.label(canvas, position, top + 17, metric + ' ↑', 20, bold=True, anchor='mm')

    winners = tuple(max(column) for column in zip(*values))
    for index, ((method, label), metrics) in enumerate(zip(METHODS, values)):
        row_top = top + (index + 1) * 36
        style.band(canvas, row_top, row_top + 36, '#f7f9fc' if index % 2 == 0 else '#e7eff9')
        if method == 'larger_d' and chosen_d is not None:
            label += f'（d={chosen_d}）'
        style.label(canvas, 34, row_top + 17, label, 20, bold=index == 0)
        assert 34 * style.SCALE + canvas.textlength(label, font=font(20, index == 0)) < (positions[0] - 55) * style.SCALE
        for position, value, winner in zip(positions, metrics, winners):
            best = value == winner
            style.label(canvas, position, row_top + 17, f'{100*value:.2f}', 21,
                        bold=best, color=style.RED if best else style.INK, anchor='mm')
    bottom = top + TABLE_HEIGHT
    style.band(canvas, bottom - 1, bottom, '#b1c3d8')


def render():
    completion = json.loads((ROOT / 'completion.json').read_text(encoding='utf-8'))
    assert completion['status'] == 'COMPLETE'
    rows = read_csv(ROOT / 'primary_30_cells_metrics.csv', completion['files']['primary_30_cells_metrics.csv'])
    indexed = {(row['dataset'], row['detector'], row['method']): row for row in rows}
    assert len(indexed) == len(rows)
    goal = read_csv(ROOT / 'goal_summary.csv', completion['files']['goal_summary.csv'])
    chosen = {row['detector']: row['d'] for row in goal}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = []
    for slug, title in DATASETS:
        entry = completion['reports'][slug]
        folder = ROOT / 'reports' / slug
        receipt = json.loads(read_verified(folder / 'completion.json', entry['sha256']))
        assert receipt['status'] == 'COMPLETE' and receipt['paired'] == entry['paired']
        means = read_csv(folder / 'seed_mean_metrics.csv', receipt['files']['seed_mean_metrics.csv'])
        groups = {row['group'] for row in means if row['scope'] == 'paired_main'} - {'ALL', 'MACRO'}
        flow = f'{len(groups)} 个组等权宏平均' if groups else '全样本汇总'
        assert receipt['primary_group'] == ('MACRO' if groups else 'ALL')

        canvas_height = 102 + len(style.DETECTORS) * DETECTOR_CARD_HEIGHT + 11
        image = style.blank(style.WIDTH, canvas_height)
        canvas = ImageDraw.Draw(image)
        style.label(canvas, 22, 28, title, 30, bold=True)
        style.label(canvas, 22, 59, f'{entry["paired"]:,} 张共同有效样本 · {flow} · 红色标出各列未舍入最高值',
                    17, color=style.MUTED)
        style.label(canvas, 22, 85, 'R35 和 R36 均仅在训练时增强，外测逐图二分选档',
                    17, color=style.MUTED)

        for number, (detector, label) in enumerate(style.DETECTORS):
            values = []
            for method, _ in METHODS:
                row = indexed[slug, detector, method]
                assert row['scope'] == 'paired_main' and row['group'] == receipt['primary_group']
                assert float(row['N']) == entry['paired']
                scores = tuple(float(row[metric]) for metric in style.METRICS)
                assert all(0 <= score <= 1 for score in scores)
                values.append(scores)
            card = draw_detector(label, values, chosen[detector])
            image.paste(card, (0, (102 + number * DETECTOR_CARD_HEIGHT) * style.SCALE))
        file = OUTPUT / f'{title}.png'
        image.save(file, optimize=True)
        with Image.open(file) as saved:
            assert saved.size == image.size and saved.format == 'PNG'
            saved.verify()
        files.append(file)
        print(f'{file.name} {entry["paired"]:,} {flow}')

    with ZipFile(OUTPUT / 'six_dataset_tables.zip', 'w', compression=ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, arcname=file.name)


def render_average():
    completion = json.loads((ROOT / 'completion.json').read_text(encoding='utf-8'))
    assert completion['status'] == 'COMPLETE'
    outputs = completion['files']
    rows = read_csv(ROOT / 'primary_30_cells_metrics.csv', outputs['primary_30_cells_metrics.csv'])
    reference = read_csv(ROOT / 'equal_weight_30_cells_summary.csv', outputs['equal_weight_30_cells_summary.csv'])
    reference_by_method = {row['method']: row for row in reference}
    expected_cells = {(dataset, detector) for dataset, _ in DATASETS for detector, _ in style.DETECTORS}
    values = []
    for method, _ in METHODS:
        selected = [row for row in rows if row['method'] == method]
        assert len(selected) == len(expected_cells) == 30
        assert {(row['dataset'], row['detector']) for row in selected} == expected_cells
        for row in selected:
            assert row['scope'] == 'paired_main'
            assert row['group'] == ('ALL' if row['dataset'] == 'chameleon' else 'MACRO')
        metrics = tuple(mean(float(row[metric]) for row in selected) for metric in style.METRICS)
        for metric, value in zip(style.METRICS, metrics):
            assert isclose(value, float(reference_by_method[method][metric]), rel_tol=0, abs_tol=1e-14)
        values.append(metrics)
        print(method, *(f'{100*value:.2f}' for value in metrics))

    image = style.blank(style.WIDTH, 67 + TABLE_HEIGHT + 11)
    canvas = ImageDraw.Draw(image)
    style.label(canvas, 22, 25, '五个鉴伪器 × 六个数据集平均结果', 27, bold=True)
    style.label(canvas, style.WIDTH - 24, 25, '单位：%', 16, color=style.MUTED, anchor='rm')
    style.label(canvas, 22, 53, '30 个组合等权平均 · 红色标出各列未舍入最高值',
                16, color=style.MUTED)
    draw_table(canvas, 67, values)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'average_5_detectors_6_datasets.png'
    image.save(path, optimize=True)
    with Image.open(path) as saved:
        assert saved.size == image.size
        saved.verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--average', action='store_true', help='Render only the 30-cell average table')
    if parser.parse_args().average:
        render_average()
    else:
        render()
