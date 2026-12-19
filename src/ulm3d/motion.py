"""Apply a known translation before clutter filtering and localization."""

import numpy as np
from scipy.fft import fftn, ifftn
from scipy.ndimage import fourier_shift


def compensate(iq, shift_voxels):
    """Pull complex data from x + shift into x. Shift follows the input axis order."""
    iq = np.asarray(iq)
    shift = np.asarray(shift_voxels, dtype=float)
    if iq.ndim != 3 or not iq.size or not np.iscomplexobj(iq) or not np.isfinite(iq).all():
        raise ValueError("iq must be a nonempty, finite 3D complex array")
    if shift.shape != (3,) or not np.isfinite(shift).all():
        raise ValueError("shift_voxels must contain three finite offsets")
    pad = 16
    padded = np.pad(iq, pad, mode="reflect")
    corrected = ifftn(fourier_shift(fftn(padded), -shift))
    return corrected[pad:-pad, pad:-pad, pad:-pad].copy()
