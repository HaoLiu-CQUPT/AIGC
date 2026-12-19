"""Render five Synthbuster tables from the checked server summaries."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ('AUC', 'AP', 'ACC', 'BACC', 'precision', 'F1')
HEADERS = ('AUC ↑', 'AP ↑', 'ACC ↑', 'BACC ↑', 'Precision ↑', 'F1 ↑')
SCOPE = 'dda_development_disjoint'
DATASETS = {}

def render(dataset, detector, rows, destination):
    dataset_name, _, generators, scope = DATASETS[dataset]
    windows = Path('C:/Windows/Fonts/msyh.ttc')
    if windows.exists():
        font = FontProperties(fname=windows)
        bold = FontProperties(fname=windows.with_name('msyhbd.ttc'))
    else:
        noto = Path('/usr/share/fonts/opentype/noto')
        font = FontProperties(fname=noto/'NotoSansCJK-Regular.ttc')
        bold = FontProperties(fname=noto/'NotoSansCJK-Bold.ttc')
    number = FontProperties(family='DejaVu Sans')
    number_bold = FontProperties(family='DejaVu Sans', weight='bold')
    blue, ink, muted, red = '#2C5B9E', '#172539', '#445570', '#C7222B'
    figure = plt.figure(figsize=(13.2, 6.25), dpi=185, facecolor='white')
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 20))
    ax.axis('off')

    def put(x, y, label, size, prop=font, color=ink, align='left'):
        ax.text(x, y, label, fontsize=size, fontproperties=prop, color=color, ha=align, va='center')

    test_name = '配对评测'
    put(2.2, 18.85, f'{detector}  ·  {dataset_name} {test_name}', 23, bold)
    put(2.2, 17.64, f'{generators} 个生成器等权 MACRO  ·  三种子指标均值（%）', 11.5, font, muted)
    put(2.2, 16.70, f'{scope}  ·  固定 p_fake > 0.5  ·  0 真 / 1 假', 10.6, font, muted)
    left, right, top, step = 2.1, 97.9, 14.86, 1.09
    ax.add_patch(Rectangle((left, top), right-left, 1.13, facecolor='#F0F5FC', linewidth=0))
    put(2.8, top+0.565, '方法', 11.6, bold)
    xs = (36, 47.6, 59.2, 70.8, 82.4, 94)
    for x, label in zip(xs, HEADERS):
        put(x, top+0.565, label, 11.1, number_bold, ink, 'center')
    ax.hlines(top, left, right, colors=blue, linewidth=1.4)

    values = [[float(row[key]) for key in COLUMNS] for row in rows]
    best = [max(col) for col in zip(*values)]
    for index, (row, scores) in enumerate(zip(rows, values)):
        boundary = top-step*index
        center = boundary-step/2
        if row['method'] == 'native_full':
            ax.add_patch(Rectangle((left, boundary-step), right-left, step, facecolor='#F6F8FC', linewidth=0))
        if index in (1, 4, 7):
            ax.hlines(boundary, left, right, colors='#DCE5F2', linewidth=.65)
        put(2.8, center, row['label'], 11.25, bold if index == 0 else font)
        for x, value, peak in zip(xs, scores, best):
            winner = abs(value-peak) <= 1e-12
            put(x, center, f'{value*100:.2f}', 11.7, number_bold if winner else number,
                red if winner else ink, 'center')
    ax.hlines(top-step*len(rows), left, right, colors=blue, linewidth=1.4)
    put(2.2, 2.07, '红色为本表最优值。AP 以假图为正类，按分数排序计算。八档 TCN 只用 J75–J40。', 10.4, font, muted)
    put(2.2, 1.22, '12 档和八档 + Lrel 均保留 VAE。逐生成器、整数混淆矩阵和 R05 配对差值见实验明细。', 10.4, font, muted)
    path = destination / f'{dataset_name}_{detector}_six_metrics.png'
    figure.savefig(path)
    plt.close(figure)
    print(path)


def main():
    receipt = json.loads((ROOT / 'completion.json').read_text(encoding='utf8'))
    assert receipt['status'] == 'COMPLETE'
    count = receipt['scopes'][SCOPE]
    DATASETS['synthbuster'] = ('Synthbuster', SCOPE, 9,
        f'{count:,} 张共同有效图  ·  {count//10:,} 张 RAISE-1k 真图 + {count//10*9:,} 张假图')
    groups = defaultdict(list)
    with (ROOT / 'presentation_data.csv').open(encoding='utf8', newline='') as stream:
        for row in csv.DictReader(stream):
            dataset = row['dataset']
            if row['scope'] == DATASETS[dataset][1] and row['method'] != 'R05_full_framework':
                groups[dataset, row['display_detector']].append(row)
    assert len(groups) == 5
    destination = ROOT / 'tables'
    destination.mkdir(exist_ok=True)
    for (dataset, detector), rows in groups.items():
        assert len(rows) == 11 and rows[0]['method'] == 'native_full'
        render(dataset, detector, rows, destination)


if __name__ == '__main__':
    main()
