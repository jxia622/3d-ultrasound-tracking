"""Link consecutive localizations in one acquisition window and one frequency band."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

WINDOW = 10
_TIME = np.linspace(-1.0, 1.0, WINDOW)
_DESIGN = np.column_stack((np.ones(WINDOW), _TIME, _TIME**2))
_FIT = np.linalg.pinv(_DESIGN)


@dataclass(frozen=True)
class Tracks:
    """Each row preserves the ten input indices and its fitted XYZ quadratic."""

    indices: NDArray[np.int64]
    coefficients: NDArray[np.float64]
    candidates: int


def _successors(xyz, frame, gate):
    # Work on observed frames only. Missing frames break chains even for close points.
    nxt = np.full(len(frame), -1, dtype=np.int64)
    edges = np.flatnonzero(np.diff(frame)) + 1
    bounds = [0, *edges, len(frame)]
    for i, j, k in zip(bounds, bounds[1:], bounds[2:]):
        if frame[j] - frame[i] != 1:
            continue
        a, b = xyz[i:j], xyz[j:k]
        distance, forward = cKDTree(b).query(a)
        backward = cKDTree(a).query(b)[1]
        mutual = backward[forward] == np.arange(len(a))
        keep = np.flatnonzero(mutual & (distance <= gate))
        nxt[i + keep] = j + forward[keep]
    return nxt


def _windows(nxt):
    # Keep all valid starts, including overlapping windows on longer chains.
    starts = np.arange(len(nxt))
    paths = np.empty((len(nxt), WINDOW), dtype=np.int64)
    paths[:, 0] = starts
    for step in range(1, WINDOW):
        targets = nxt[paths[starts, step - 1]]
        valid = targets >= 0
        starts = starts[valid]
        paths[starts, step] = targets[valid]
    return paths[starts]


def _consistent(coeff):
    steps = np.diff(_DESIGN @ coeff, axis=1)
    length = np.linalg.norm(steps, axis=2)
    moving = length.min(axis=1) > 1e-9
    dots = (steps[:, 1:] * steps[:, :-1]).sum(axis=2)
    threshold = np.cos(np.pi / 4) * length[:, 1:] * length[:, :-1]
    heading = (dots >= threshold - 1e-15).all(axis=1)
    changes = np.abs(np.diff(length, axis=1))
    stable = (changes <= 0.5 * length.mean(axis=1, keepdims=True) + 1e-12).all(axis=1)
    return moving & heading & stable


def track(xyz_mm: ArrayLike, frame: ArrayLike, *, gate_mm: float = 2.5) -> Tracks:
    """Fit every valid ten-frame window. Input rows must be in frame order."""
    xyz = np.asarray(xyz_mm, dtype=np.float64)
    frame = np.asarray(frame)
    if frame.ndim != 1 or frame.dtype.kind not in "iu" or np.any(frame < 0):
        raise ValueError("frame must be a vector of nonnegative integers")
    if np.any(frame[1:] < frame[:-1]):
        raise ValueError("frame must be sorted in nondecreasing order")
    if xyz.shape != (len(frame), 3) or not np.isfinite(xyz).all():
        raise ValueError("xyz_mm must contain one finite XYZ row per frame entry")
    if not np.isfinite(gate_mm) or gate_mm <= 0:
        raise ValueError("gate_mm must be finite and positive")

    paths = _windows(_successors(xyz, frame, gate_mm))
    coeff = _FIT @ xyz[paths]
    keep = _consistent(coeff)
    return Tracks(paths[keep], coeff[keep], len(paths))
