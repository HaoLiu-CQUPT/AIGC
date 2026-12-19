import numpy as np


def qualities(start):
    start = np.asarray(start, dtype=np.int64)
    assert np.all((start >= 8) & (start <= 99))
    return (1 + ((start[..., None] - 1)*np.arange(7, -1, -1) + 3)//7).astype('uint8')


def first_crossing(differences, threshold):
    above = differences > threshold
    return np.where(above.any(axis=-1), 99 - above.argmax(axis=-1), 0)


def bracket_search(count, measure, threshold, anchors):
    """Return an observed crossing or zero if the coarse probes find none."""
    upper = np.full(count, 100, dtype=np.int64)
    lower = np.zeros(count, dtype=np.int64)
    for quality in anchors:
        rows = np.flatnonzero(lower == 0)
        if not len(rows):
            break
        crossed = measure(rows, np.full(len(rows), quality)) > threshold
        lower[rows[crossed]] = quality
        upper[rows[~crossed]] = quality
    while True:
        rows = np.flatnonzero((lower > 0) & (upper-lower > 1))
        if not len(rows):
            return lower
        middle = (upper[rows]+lower[rows])//2
        crossed = measure(rows, middle) > threshold
        lower[rows[crossed]] = middle[crossed]
        upper[rows[~crossed]] = middle[~crossed]
