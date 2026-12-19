"""J75-first selection and exact fallback over the ordered quality candidates."""
import numpy as np


def select(distances, threshold, gap=3, count=8):
    """Return selected slots, fallback codes (0/1/2), and effective thresholds."""
    size, width, other = distances.shape
    assert width == other and (count-1)*gap < width and np.isfinite(distances).all()
    axis = np.arange(width)
    rows = np.arange(size)
    distances = distances.copy()
    distances[:, axis[None, :] - axis[:, None] < gap] = -np.inf
    picks = np.zeros((size, count), dtype=np.uint8)
    active = np.ones(size, dtype=bool)
    applied = np.full(size, threshold, dtype=distances.dtype)
    for step in range(1, count):
        eligible = distances[rows, picks[:, step-1]] >= threshold
        active &= eligible.any(axis=1)
        picks[:, step] = eligible.argmax(axis=1)

    mode = np.zeros(size, dtype=np.uint8)
    fallback = np.flatnonzero(~active)
    if len(fallback):
        edges = distances[fallback]
        # capacity[k][image, start] is the best bottleneck over k future moves.
        capacity = [np.full((len(fallback), width), np.inf, dtype=edges.dtype)]
        for _ in range(count-1):
            capacity.append(np.minimum(edges, capacity[-1][:, None, :]).max(axis=2))
        best = capacity[-1][:, 0]
        limit = np.minimum(best, threshold)
        assert np.all(best >= 0)
        applied[fallback] = limit
        mode[fallback] = np.where(best >= threshold, 1, 2)
        rows_fallback = np.arange(len(fallback))
        for step in range(1, count):
            next_edges = edges[rows_fallback, picks[fallback, step-1]]
            possible = (next_edges >= limit[:, None]) & (capacity[count-1-step] >= limit[:, None])
            assert possible.any(axis=1).all()
            picks[fallback, step] = possible.argmax(axis=1)

    steps = distances[rows[:, None], picks[:, :-1], picks[:, 1:]]
    assert np.all(np.diff(picks.astype(int), axis=1) >= gap)
    assert np.all(steps >= applied[:, None])
    return picks, mode, applied, steps


def rms_distances(candidates):
    import torch

    return torch.cdist(candidates, candidates, p=2, compute_mode='donot_use_mm_for_euclid_dist').div_(
        candidates.shape[-1]**0.5).cpu().numpy()
