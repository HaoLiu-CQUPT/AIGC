import csv
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parent
WIDTH = 1000
CARD_HEIGHT = 202
SCALE = 2
INK = '#172b40'
MUTED = '#50647a'
RED = '#bc2026'
WHITE = '#ffffff'
METHODS = (
    ('native_full', '原图原分类头（Baseline）'),
    ('fixed', '固定八档（Conv1d · 1 层 × 核 3）'),
    ('feature_first', '先提特征再选八档'),
)
METRICS = ('ACC', 'AP', 'BACC', 'AUC')
DETECTORS = (
    ('dda', 'DDA'), ('univfd', 'UnivFD'), ('rine4', 'RINE'),
    ('fatformer', 'FatFormer'), ('c2pclip', 'C2P-CLIP'),
)
DATASETS = (
    ('a01', 'AIGCDetectBenchmark', 'historical_common', 152581),
    ('genimage', 'GenImage', 'dda_development_disjoint', 99991),
)


def blank(width, height):
    return Image.new('RGB', (width*SCALE, height*SCALE), WHITE)


def font(size, bold):
    path = Path(os.environ['WINDIR'])/'Fonts'/('msyhbd.ttc' if bold else 'msyh.ttc')
    return ImageFont.truetype(str(path), size*SCALE)


def label(canvas, left, top, content, size, *, bold=False, color=INK, anchor='lm'):
    canvas.text((left*SCALE, top*SCALE), content, font=font(size,bold), fill=color, anchor=anchor)


def band(canvas, top, bottom, color):
    canvas.rectangle((22*SCALE, top*SCALE, (WIDTH-22)*SCALE-1, bottom*SCALE-1), fill=color)


def table(title, detector, values, *, standalone):
    image = blank(WIDTH, CARD_HEIGHT)
    canvas = ImageDraw.Draw(image)
    label(canvas, 22, 23, f'{title}  /  {detector}' if standalone else detector, 24, bold=True)
    label(canvas, WIDTH-24, 23, '单位：%', 16, color=MUTED, anchor='rm')
    band(canvas, 46, 82, '#dce8f5')
    band(canvas, 82, 118, '#f7f9fc')
    band(canvas, 118, 154, '#e7eff9')
    band(canvas, 154, 190, '#f7f9fc')
    band(canvas, 81, 82, '#b1c3d8')
    band(canvas, 189, 190, '#b1c3d8')
    positions = (494, 630, 766, 902)
    label(canvas, 34, 63, '方法', 20, bold=True)
    for position, metric in zip(positions, METRICS):
        label(canvas, position, 63, metric+' ↑', 20, bold=True, anchor='mm')
    winners = tuple(max(column) for column in zip(*values))
    for index, ((_, name), metrics) in enumerate(zip(METHODS, values)):
        center = 99+index*36
        label(canvas, 34, center, name, 20, bold=index==0)
        for position, value, winner in zip(positions, metrics, winners):
            best = value == winner
            label(canvas, position, center, f'{100*value:.2f}', 21,
                  bold=best, color=RED if best else INK, anchor='mm')
    return image


def read_metrics():
    completion = json.loads((SOURCE/'completion.json').read_text(encoding='utf-8'))
    assert completion['status'] == 'COMPLETE'
    assert len(completion['external']) == len(DATASETS)*len(DETECTORS)
    path = SOURCE/'seed_mean_metrics.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == completion['files'][path.name]
    with path.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['group']=='MACRO']
    index = {(row['dataset'],row['detector'],row['scope'],row['method']): row for row in rows}
    assert len(index) == len(rows)
    return index


def main():
    metrics = read_metrics()
    for dataset, title, scope, image_count in DATASETS:
        top, step = 83, CARD_HEIGHT+8
        sheet = blank(WIDTH, top+len(DETECTORS)*step)
        canvas = ImageDraw.Draw(sheet)
        label(canvas, 22, 26, title, 29, bold=True)
        label(canvas, 22, 57, f'R21 外测 · {image_count:,} 张 · 生成器宏平均 · 红色为该列最高值', 17, color=MUTED)
        for position, (detector, display) in enumerate(DETECTORS):
            scores = [tuple(float(metrics[dataset,detector,scope,method][key]) for key in METRICS)
                      for method,_ in METHODS]
            assert all(0 <= value <= 1 for row in scores for value in row)
            single = table(title,display,scores,standalone=True)
            single.save(OUTPUT/f'{dataset}_{detector}.png', optimize=True)
            sheet.paste(table(title,display,scores,standalone=False), (0,(top+position*step)*SCALE))
        sheet.save(OUTPUT/f'{dataset}_overview.png', optimize=True)


if __name__ == '__main__':
    main()
