"""八档 JPEG 质量选择。只依赖 NumPy，图像解码与鉴伪器前向由调用方负责。"""

from collections.abc import Callable

import numpy as np

from .config import ANCHORS, Detector


def quality_grid(start):
    """从起点到 Q1 等距取八档，按 R37 的整数规则取整。"""
    start = np.asarray(start)
    if not np.issubdtype(start.dtype, np.integer) or np.any((start < 8) | (start > 99)):
        raise ValueError("JPEG start must be an integer in [8, 99]")
    span = start.astype(np.int64)[..., None] - 1
    return (1 + (span * np.arange(7, -1, -1) + 3) // 7).astype(np.uint8)


def first_crossing(differences, threshold):
    """逐档扫描 Q99 到 Q1 的完整响应，0 表示从未严格越线。"""
    differences = np.asarray(differences)
    if differences.shape[-1:] != (99,) or not np.isfinite(differences).all():
        raise ValueError("Expected 99 finite differences per curve")
    above = differences > threshold
    return np.where(above.any(axis=-1), 99 - above.argmax(axis=-1), 0)


def select_qualities(
    count: int,
    measure: Callable[[np.ndarray, np.ndarray], np.ndarray],
    detector: Detector,
) -> tuple[np.ndarray, np.ndarray]:
    """外测逐图选档，返回观测到的起点和用回退值补齐后的 [B, 8] 档位。

    measure(rows, q) 按行返回 |p_fake(JPEG_q) - p_fake(原图)|。
    只在锚点越线后做二分，非单调响应中的短峰可能被漏掉。
    """
    lower = np.zeros(count, dtype=np.int64)
    upper = np.full(count, 100, dtype=np.int64)

    def probe(rows, q):
        delta = np.asarray(measure(rows, q))
        if delta.shape != rows.shape or not np.isfinite(delta).all():
            raise ValueError("Expected one finite probability difference per query")
        crossed = delta > detector.threshold
        lower[rows[crossed]] = q[crossed]
        upper[rows[~crossed]] = q[~crossed]

    for anchor in ANCHORS:
        rows = np.flatnonzero(lower == 0)
        if not rows.size:
            break
        probe(rows, np.full(rows.size, anchor))

    while True:
        rows = np.flatnonzero((lower > 0) & (upper - lower > 1))
        if not rows.size:
            break
        probe(rows, (upper[rows] + lower[rows]) // 2)

    return lower, quality_grid(np.where(lower > 0, lower, detector.start))
