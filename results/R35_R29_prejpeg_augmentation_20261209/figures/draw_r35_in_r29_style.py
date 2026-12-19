"""Adapt the project's R29 framework drawing to the verified R35 protocol."""

from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'R29_jpeg_probability_crossing_20261202/figures/r29_adaptive_jpeg8_framework_aaai_reference.svg'
OUTPUT = HERE / 'R35_adaptive_jpeg8_augmentation_framework_r29_style.svg'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
tree = ET.parse(SOURCE)
root = tree.getroot()
source_nodes = {int(node.get('id').rsplit('-', 1)[1]): node for node in root if node.get('id', '').startswith('r29-v2-')}


def element(tag, attrs):
    return ET.Element(f'{{{SVG}}}{tag}', {key: str(value) for key, value in attrs.items()})


def rewrite(number, value, *, x=None, y=None, size=None):
    node = source_nodes[number]
    span = next(iter(node))
    span.text = value
    if x is not None:
        node.set('x', str(x))
        span.set('x', str(x))
    if y is not None:
        node.set('y', str(y))
    if size is not None:
        node.set('font-size', str(size))


def after(number, *items):
    position = list(root).index(source_nodes[number]) + 1
    for offset, item in enumerate(items):
        root.insert(position + offset, item)


def copy_node(number, id_name, **updates):
    node = deepcopy(source_nodes[number])
    node.set('id', id_name)
    for key, value in updates.items():
        node.set(key.replace('_', '-'), str(value))
    return node


def label(id_name, x, y, text, size, *, ref=71, color='#111111', bold=False, anchor='middle'):
    node = copy_node(ref, id_name, x=x, y=y, font_size=size, fill=color,
                     font_weight='bold' if bold else 'normal', text_anchor=anchor)
    node.attrib.pop('transform', None)
    for child in list(node):
        node.remove(child)
    span = element('tspan', {'x': x, 'dy': 0})
    span.text = text
    node.append(span)
    return node


def line(ref, id_name, points, *, arrow=True):
    node = copy_node(ref, id_name, points=' '.join(f'{x},{y}' for x, y in points))
    if not arrow:
        node.attrib.pop('marker-end', None)
    return node


def move(number, dy):
    """Translate a retained shape and its individual text lines together."""
    source_nodes[number].set('transform', f'translate(0 {dy})')


root.set('viewBox', '0 0 1770 1000')
root.set('height', '1000')
background = next(node for node in root if node.tag == f'{{{SVG}}}rect')
background.set('height', '1000')
title = element('title', {})
title.text = 'R35 自适应八档 JPEG 鉴伪与训练增强'
description = element('desc', {})
description.text = (
    '按项目 R29 示意图的版式与原示例图改绘。'
    '图像示例为 Wikimedia Commons 的 Grace Hopper.jpg。'
    'R35 使用各鉴伪器的原生预处理。训练固定八档，仅增强组在偶数轮使用增强视图。'
    '验证和外测以干净视图逐图二分，未越线时回退训练八档。'
)
root.insert(0, description)
root.insert(0, title)

# (a) Preserve the R29 diagram's layout, including its two image examples.
rewrite(1, 'R35 自适应八档 JPEG 鉴伪与训练增强', size=34)
rewrite(4, '原始图像')
source_nodes[8].set('points', '203,157 234,157')
after(8,
      copy_node(23, 'r35-native-preprocess', x=240, y=123, width=181, height=68, rx=8),
      label('r35-native-title', 330.5, 152, '原生图像预处理', 20, bold=True),
      label('r35-native-body', 330.5, 177, '各鉴伪器自身几何变换', 15),
      line(8, 'r35-native-to-original', [(421, 157), (478, 157)]))
source_nodes[9].set('cx', '449')
source_nodes[10].set('points', '449,157 449,242 126,242 126,305')
after(10, label('r35-clean-view', 448, 140, 'x', 20, ref=95))
rewrite(11, '由同一干净视图 x 独立压缩各探测档', x=142, y=270, size=16)
rewrite(35, '逐图自适应选档')
rewrite(37, '从越线起点到 Q1 取八档', size=17)
rewrite(48, '离线锁定 d 与 Qtrain')
rewrite(49, '在干净原生视图上按鉴伪器确定', size=16)
rewrite(52, '锁定参数用于逐图选档')
rewrite(57, '单层 Conv1d · 核 3', y=285, size=16)
after(57, label('r35-mean-pool', 1376.5, 304, '沿质量轴均值池化', 15, ref=56))
rewrite(68, '验证与外测用干净视图逐图二分')
rewrite(69, '(a) R35 验证与外测总览')

# (b) Keep the original grey/blue nodes and put the new training view path underneath.
rewrite(71, 'DDA 开发图')
rewrite(72, '100 组 · 200 张', size=16)
rewrite(75, '扫描 Δp(q)')
rewrite(76, '干净原生视图')
after(76, label('r35-pilot-qscan', 290, 685, 'Q99 → Q1', 15, ref=76))
rewrite(79, '锁定 d、Qtrain')
rewrite(80, 'Qtrain → Q1 取八档')
root.remove(source_nodes[81])
after(80,
      copy_node(70, 'r35-train-native', x=55, y=723, width=124, height=79),
      label('r35-train-native-title', 117, 752, '原生预处理', 19),
      label('r35-train-native-body', 117, 780, 'DDA 训练图', 17),
      line(73, 'r35-train-to-augmentation', [(182, 763), (206, 763)]),
      copy_node(78, 'r35-augmentation', x=213, y=716, width=154, height=93),
      label('r35-augmentation-title', 290, 740, 'JPEG 前轻量增强', 18, bold=True),
      label('r35-augmentation-odd', 290, 761, '奇数轮用干净视图', 15),
      label('r35-augmentation-even', 290, 781, '偶数轮用增强视图', 15),
      label('r35-augmentation-ops', 290, 799, '缩放、调色、高斯模糊', 13),
      line(77, 'r35-augmentation-to-jpeg', [(370, 763), (391, 763)]),
      copy_node(74, 'r35-training-jpeg', x=397, y=723, width=148, height=79),
      label('r35-training-jpeg-title', 471, 752, '同一训练视图', 19),
      label('r35-training-jpeg-body', 471, 780, '原图＋固定八档 JPEG', 14),
      line(51, 'r35-fixed-grid-to-jpeg', [(471, 699), (471, 718)]),
      line(73, 'r35-jpeg-to-model', [(548, 763), (570, 763)]))
for number in range(82, 91):
    move(number, 108)
rewrite(83, '固定八档训练')
rewrite(84, '仅更新模块 A/B')
rewrite(91, '50,000 张训练 · 5,000 张干净验证图逐图二分 · 三个种子', y=880, size=18)
after(80, label('r35-clean-training-control', 55, 841, '无增强对照每轮使用干净视图，与增强组共用固定训练八档。',
                16, ref=91, anchor='start'))
after(91, label('r35-checkpoint-selection', 57, 905, '固定 0.5 判假阈值，按最高验证 BACC 冻结 A/B 权重。',
                17, ref=91, anchor='start'))
rewrite(92, '(b) 离线选档与 JPEG 前训练增强', y=946, size=24)

# (c) Retain the reference's score circles, trapezoids, and dashed search loop.
for number in range(93, 127):
    move(number, 52)
rewrite(126, '所有锚点均未越线时，回退至 Qtrain 对应的固定八档。', y=775, size=18)
after(126, label('r35-q99-case', 915, 856, 'Q99 越线时直接取 Q99，八档均从同一干净视图独立压缩。',
                 17, ref=126, anchor='start'))
rewrite(127, '(c) 逐图二分并生成八个 JPEG 档位', y=946, size=24)
for number in range(128, 132):
    move(number, 126)

tree.write(OUTPUT, encoding='utf-8', xml_declaration=True)
