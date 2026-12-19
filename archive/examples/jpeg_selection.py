"""Exercise the R37 quality search with synthetic probability differences."""

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
R37 = ROOT / "results" / "R37_R29_per_detector_d_20261214"
sys.path.insert(0, str(R37 / "scripts"))
from crossing import bracket_search, first_crossing, qualities


def main():
    config = json.loads((R37 / "config.json").read_text(encoding="utf-8"))
    threshold = config["detector_d"]["dda"]
    fallback = config["expected_q"]["dda"]
    anchors = config["search_anchors"]
    q = np.arange(99, 0, -1)

    # Illustrative curves only. Equality at Q61 does not count as crossing.
    curves = np.stack([
        np.where(q < 61, threshold + 0.01, threshold),
        np.zeros_like(q, dtype=float),
        np.where(q == 88, threshold + 0.01, 0.0),
    ])

    def measure(rows, quality):
        return curves[rows, 99 - quality]

    exhaustive = first_crossing(curves, threshold)
    observed = bracket_search(len(curves), measure, threshold, anchors)
    grid = qualities(np.where(observed > 0, observed, fallback))
    np.testing.assert_array_equal(exhaustive, [60, 0, 88])
    np.testing.assert_array_equal(observed, [60, 0, 0])
    np.testing.assert_array_equal(grid[1], [34, 29, 25, 20, 15, 10, 6, 1])
    np.testing.assert_array_equal(grid[2], grid[1])
    assert grid.shape == (3, 8) and np.all(grid[:, :-1] > grid[:, 1:])
    print("case         full scan   search   selected JPEG qualities")
    for i, case in enumerate(["monotone", "flat", "narrow peak"]):
        print(f"{case:12} {exhaustive[i]:9} {observed[i]:8}   {grid[i].tolist()}")


if __name__ == "__main__":
    main()
