"""用合成曲线展示选档与回退。只需安装 NumPy。"""

import numpy as np

from aigc.config import DETECTORS
from aigc.quality import first_crossing, select_qualities


def main():
    detector = DETECTORS["dda"]
    q = np.arange(99, 0, -1)
    curves = np.stack([
        np.where(q < 61, detector.threshold + 0.01, detector.threshold),
        np.zeros_like(q, dtype=float),
        np.where(q == 88, detector.threshold + 0.01, 0.0),
    ])

    def measure(rows, quality):
        return curves[rows, 99 - quality]

    full = first_crossing(curves, detector.threshold)
    found, grid = select_qualities(len(curves), measure, detector)
    print("case         full scan   search   selected JPEG qualities")
    for i, case in enumerate(["monotone", "flat", "narrow peak"]):
        print(f"{case:12} {full[i]:9} {found[i]:8}   {grid[i].tolist()}")


if __name__ == "__main__":
    main()
