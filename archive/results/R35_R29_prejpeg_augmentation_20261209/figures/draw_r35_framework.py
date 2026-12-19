"""Render the R35 framework from the locked training and inference protocol."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Polygon


OUT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1800, 968
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
fig = plt.figure(figsize=(18, HEIGHT / 100), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
ax.set_axis_off()
fonts = {
    False: FontProperties(fname="C:/Windows/Fonts/msyh.ttc"),
    True: FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc", weight="bold"),
}

INK = "#182f45"
MUTED = "#456075"
LINE = "#476075"
BORDER = "#b8c9d6"
PANEL = "#f8fafc"
NEUTRAL = "#ffffff"
FROZEN = "#edf2f6"
BLUE = "#e6effa"
BLUE_LINE = "#3b648d"
GREEN = "#e4f3eb"
GREEN_LINE = "#247054"
AMBER = "#fff1d9"
AMBER_LINE = "#90601c"


def label(x, y, value, size=19, *, bold=False, color=INK, align="left"):
    ax.text(x, y, value, va="center", ha=align, fontsize=size * .72,
            fontproperties=fonts[bold], color=color, zorder=6)


def rect(x, y, width, height, *, fill=NEUTRAL, edge=BORDER, radius=12, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=1.15, zorder=z,
    ))


def wire(*points, color=LINE, dashed=False, arrow=True):
    """Draw an orthogonal connector with its arrow along the final segment."""
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=1.42, solid_capstyle="round",
            linestyle=(0, (4, 3)) if dashed else "-", zorder=3)
    if arrow:
        x, y = points[-1]
        px, py = points[-2]
        length = ((x - px) ** 2 + (y - py) ** 2) ** .5
        dx, dy = (x - px) / length, (y - py) / length
        tip = (x, y)
        left = (x - 10 * dx + 4.6 * dy, y - 10 * dy - 4.6 * dx)
        right = (x - 10 * dx - 4.6 * dy, y - 10 * dy + 4.6 * dx)
        ax.add_patch(Polygon([tip, left, right], closed=True, color=color, zorder=4))


def dot(x, y):
    ax.add_patch(Circle((x, y), 3.1, color=LINE, zorder=5))


def node(x, y, width, height, title, *lines, fill=NEUTRAL, edge=BORDER, accent=INK, title_size=20):
    rect(x, y, width, height, fill=fill, edge=edge, radius=9)
    spacing = 22
    top = y + height / 2 - len(lines) * spacing / 2
    label(x + width / 2, top, title, title_size, bold=True, align="center", color=accent)
    for i, line in enumerate(lines, 1):
        label(x + width / 2, top + i * spacing, line, 16, align="center", color=MUTED)


def panel(x, y, width, height, letter, heading, context):
    rect(x, y, width, height, fill=PANEL, edge="#d4dfe8", radius=14, z=0)
    rect(x + 20, y + 15, 36, 26, fill=BLUE, edge=BLUE, radius=5)
    label(x + 38, y + 28, letter, 18, bold=True, align="center", color=BLUE_LINE)
    label(x + 68, y + 29, heading, 23, bold=True)
    label(x + width - 20, y + 29, context, 16, align="right", color=MUTED)


def view_icon(x, y):
    rect(x, y, 48, 35, fill=BLUE, edge="#b6cce0", radius=5)
    ax.add_patch(Circle((x + 34, y + 10), 3.4, facecolor=AMBER_LINE, edgecolor="none", zorder=5))
    ax.add_patch(Polygon([
        (x + 4, y + 30), (x + 17, y + 15), (x + 24, y + 23),
        (x + 31, y + 17), (x + 44, y + 30),
    ], closed=True, facecolor=BLUE_LINE, edgecolor="none", zorder=5))


label(30, 41, "R35 自适应八档 JPEG 鉴伪", 36, bold=True)
label(31, 76, "JPEG 前轻量训练增强 · 干净图像逐图二分选档", 20, color=MUTED)

# (a) Validation and inference.
panel(28, 104, 1744, 330, "a", "验证与外测总览", "鉴伪器 F 与原分类头冻结")
rect(55, 229, 111, 77, radius=9)
view_icon(86.5, 237)
label(110.5, 288, "输入图像", 17, bold=True, align="center")
node(198, 229, 200, 77, "原生图像预处理", "各鉴伪器自身几何变换", fill=BLUE, edge="#a8bfd6")
node(458, 295, 175, 73, "JPEG 探测", "各档从 x 独立编码", fill=FROZEN)
node(658, 166, 163, 70, "冻结鉴伪器 F", "原图前向", fill=FROZEN)
node(658, 295, 163, 73, "同一鉴伪器 F", "JPEG 前向", fill=FROZEN)
node(906, 213, 204, 118, "逐图二分选八档",
     r"$\Delta p(q)=|p(x_q)-p(x)|$", r"输出 $q_1,\ldots,q_8$",
     fill=AMBER, edge="#daae62", accent=AMBER_LINE)
node(1142, 229, 155, 98, "取八档特征", "复用探测特征", "缺失档补推理")
node(1330, 215, 166, 119, "模块 A", "共享投影与差分", "质量嵌入 + Conv1d",
     "核 3 + 均值池化", fill=BLUE, edge="#a8bfd6")
node(1522, 237, 113, 75, "模块 B", "融合 MLP", fill=BLUE, edge="#a8bfd6")
node(1659, 237, 85, 75, "判假", r"$p_{\mathrm{fake}}>0.5$", fill=NEUTRAL)

wire((166, 267), (198, 267))
wire((398, 267), (428, 267), (428, 201), (658, 201))
wire((428, 267), (428, 332), (458, 332))
dot(428, 267)
label(469, 188, r"干净视图 $x$", 17, color=MUTED)
wire((633, 332), (658, 332))
wire((821, 201), (870, 201), (870, 237), (906, 237))
wire((821, 332), (870, 332), (870, 308), (906, 308))
label(841, 231, r"$p(x)$", 17, align="center", color=MUTED)
label(842, 310, r"$p(x_q)$", 17, align="center", color=MUTED)
wire((838, 201), (838, 155), (1413, 155), (1413, 215))
dot(838, 201)
label(1125, 141, r"原图特征 $h_0$", 17, align="center", color=MUTED)
wire((843, 332), (843, 391), (1220, 391), (1220, 327))
dot(843, 332)
label(1030, 377, r"缓存已探测的 JPEG 特征 $h_q$", 17, align="center", color=MUTED)
wire((1110, 273), (1142, 273), color=AMBER_LINE)
wire((1297, 273), (1330, 273))
wire((1496, 274), (1522, 274))
wire((1635, 274), (1659, 274))
label(53, 408, "两路前向均沿用原鉴伪器的张量化和归一化", 16, color=MUTED)
label(1736, 391, r"R16 特征标准化 · 原图投影与池化响应经 $E_J$ 融合", 16, color=MUTED, align="right")

# (b) Development and training.
panel(28, 456, 864, 461, "b", "开发选档与训练增强", "每个鉴伪器单独锁定 d")
node(53, 522, 170, 83, "DDA 开发样本", "100 组 · 200 张干净图")
node(249, 522, 177, 83, "逐档扫描原头", "原生视图 · Q99→Q1")
node(452, 522, 158, 83, "锁定参数", r"$d$ 与 $Q_{\mathrm{train}}$", fill=BLUE, edge="#a8bfd6")
node(636, 522, 228, 83, "确定固定训练八档", r"$Q_{\mathrm{train}}$ 到 Q1 等距取整",
     fill=BLUE, edge="#a8bfd6")
wire((223, 564), (249, 564))
wire((426, 564), (452, 564))
wire((610, 564), (636, 564))

node(53, 663, 145, 94, "原生预处理", "DDA 训练图", "50,000 张", fill=NEUTRAL)
node(224, 644, 207, 132, "JPEG 前轻量增强", "奇数轮用干净视图",
     "偶数轮用可复现增强视图", "缩放 · 颜色扰动 · 高斯模糊",
     fill=GREEN, edge="#83b39d", accent=GREEN_LINE)
node(457, 663, 182, 94, "同一训练视图", "无 JPEG 原图分支",
     "8 档 JPEG 各自编码")
node(666, 663, 198, 94, "联合训练 A/B", "冻结鉴伪器和原头",
     "BCE + 渐增 SupCon", fill=BLUE, edge="#a8bfd6")
wire((198, 710), (224, 710), color=GREEN_LINE)
wire((431, 710), (457, 710), color=GREEN_LINE)
wire((639, 710), (666, 710))
wire((750, 605), (750, 626), (548, 626), (548, 663), color=BLUE_LINE, dashed=True)
wire((126, 757), (126, 800), (548, 800), (548, 757), color=GREEN_LINE, dashed=True)
label(330, 815, "无增强对照 · 每轮均用干净视图", 16, align="center", color=GREEN_LINE)
wire((767, 757), (767, 830), color=BLUE_LINE)

rect(53, 830, 811, 62, fill=BLUE, edge="#b7cde2", radius=7)
label(69, 849, "选模与冻结", 17, bold=True, color=BLUE_LINE)
label(69, 873, "5,000 张干净验证图 · 逐图二分 · 固定 0.5 取最高验证 BACC · 三个种子各自冻结 A/B",
      16, color=MUTED)

# (c) Per-image bracketing and fallback.
panel(908, 456, 864, 461, "c", "逐图二分与八档生成", "验证和外测 · 干净视图 x")
node(935, 537, 206, 91, "依次探测锚点", "99 · 75 · 50 · 25 · 8", r"计算 $\Delta p(q)$",
     fill=AMBER, edge="#daae62", accent=AMBER_LINE)
cx, cy = 1239, 583
ax.add_patch(Polygon([(1159, cy), (cx, 532), (1319, cy), (cx, 634)], closed=True,
                     facecolor=AMBER, edgecolor="#daae62", linewidth=1.15, zorder=2))
label(cx, 572, "锚点越线？", 18, align="center", bold=True, color=AMBER_LINE)
label(cx, 596, r"$\Delta p(q)>d$", 17, align="center", color=AMBER_LINE)
node(1348, 537, 172, 91, "越线区间二分", "更新整数 q 与 Δp", "直到区间相邻",
     fill=AMBER, edge="#daae62", accent=AMBER_LINE)
node(1548, 537, 191, 91, "采用越线起点", r"$Q_{\mathrm{start}}=Q_x$",
     "Q99 越线时直接取 Q99")
node(1150, 695, 178, 74, "回退至训练起点", r"$Q_{\mathrm{start}}=Q_{\mathrm{train}}$",
     fill=FROZEN)
node(1518, 704, 221, 95, "生成八个 JPEG 档位", r"$Q_{\mathrm{start}}$ 到 Q1 含两端",
     "等距取整并按质量排序", fill=AMBER, edge="#daae62", accent=AMBER_LINE)

wire((1141, 583), (1159, 583), color=AMBER_LINE)
wire((1319, 583), (1348, 583), color=AMBER_LINE)
label(1333, 567, "是", 15, align="center", color=AMBER_LINE)
wire((1520, 583), (1548, 583), color=AMBER_LINE)
wire((1239, 634), (1239, 695), color=AMBER_LINE)
label(1256, 665, "否", 15, color=AMBER_LINE)
wire((1328, 733), (1424, 733), (1424, 752), (1518, 752))
wire((1644, 628), (1644, 704), color=AMBER_LINE)

rect(935, 830, 804, 62, fill=NEUTRAL, edge=BORDER, radius=7)
label(951, 850, "原头概率随质量变化可能非单调，二分在锚点找到的越线区间内运行。", 16, color=MUTED)
label(951, 873, "返回八档质量，按（a）复用已探测的特征并补齐缺失档。", 16, color=MUTED)

wire((35, 945), (72, 945))
label(82, 945, "图像、分数或特征流", 16, color=MUTED)
wire((281, 945), (318, 945), color=BLUE_LINE, dashed=True)
label(328, 945, "离线固定档位", 16, color=MUTED)
wire((483, 945), (520, 945), color=GREEN_LINE, dashed=True)
label(530, 945, "干净训练对照路径", 16, color=MUTED)

title = "R35 自适应八档 JPEG 鉴伪框架"
fig.savefig(OUT / "R35_adaptive_jpeg8_augmentation_framework.png", dpi=240,
            metadata={"Title": title})
fig.savefig(OUT / "R35_adaptive_jpeg8_augmentation_framework.svg", metadata={"Title": title})
plt.close(fig)
