"""Rasterize fitted segments without allocating the dense output volume."""

import numpy as np
from numpy.typing import ArrayLike


def accumulate(coefficients: ArrayLike, *, shape_zyx=(382, 348, 512), pitch_mm=0.05):
    """Return sorted C-order voxel indices and counts, with one vote per segment per cell."""
    c = np.asarray(coefficients, dtype=np.float64)
    shape = np.asarray(shape_zyx)
    if c.ndim != 3 or c.shape[1:] != (3, 3) or not np.isfinite(c).all():
        raise ValueError("expected finite coefficients with shape (M, 3, 3)")
    if shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape <= 0):
        raise ValueError("shape_zyx must contain three positive integers")
    if not np.isfinite(pitch_mm) or pitch_mm <= 0:
        raise ValueError("pitch_mm must be finite and positive")

    # The norm of the affine derivative is convex. Its endpoint maximum bounds
    # the distance between samples over the whole fitted interval [-1, 1].
    speed = np.maximum(
        np.linalg.norm(c[:, 1] - 2 * c[:, 2], axis=1),
        np.linalg.norm(c[:, 1] + 2 * c[:, 2], axis=1),
    )
    intervals = np.maximum(9, np.ceil(4 * speed / pitch_mm).astype(int))
    votes = []
    for n in np.unique(intervals):
        ids = np.flatnonzero(intervals == n)
        t = np.linspace(-1.0, 1.0, n + 1)[None, :, None]
        batch = max(1, 131072 // (n + 1))
        for start in range(0, len(ids), batch):
            a, b, d = c[ids[start : start + batch]].transpose(1, 0, 2)
            xyz = a[:, None] + t * (b[:, None] + t * d[:, None])
            cells = np.floor(xyz / pitch_mm).astype(np.int64)
            valid = ((cells >= 0) & (cells < shape[::-1])).all(axis=2)
            flat = np.full(valid.shape, -1, dtype=np.int64)
            flat[valid] = np.ravel_multi_index(cells[valid].T[::-1], tuple(shape))
            flat.sort(axis=1)
            use = flat >= 0
            use[:, 1:] &= flat[:, 1:] != flat[:, :-1]
            votes.append(flat[use])
    hits = np.concatenate(votes) if votes else np.empty(0, dtype=np.int64)
    return np.unique(hits, return_counts=True)
