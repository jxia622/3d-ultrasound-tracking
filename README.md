# 3D ultrasound microbubble tracking

Fit short 3D trajectories from motion-corrected ultrasound localizations and reconstruct a sparse volume of microbubble paths.

[![Rotating 3D ultrasound reconstruction of a rabbit kidney in the hot colormap with a 5 mm scale bar](docs/kidney.gif)](https://jxia622.github.io/3d-ultrasound-tracking/)

**[Drag to explore the 360° reconstruction ↗](https://jxia622.github.io/3d-ultrasound-tracking/)** · [Run the demo](#quick-start) · [Use your own data](#input-and-output)

The rabbit kidney reconstruction combines **10,000 volumes at 400 Hz**. The camera rotates around a single accumulation of 1,237,064 accepted ten-frame segments. Brightness encodes projected segment votes. Overlapping windows and frequency bands can capture the same event more than once.

## Quick start

Python 3.10 or newer. The tracker runs on CPU with NumPy and SciPy.

```bash
git clone https://github.com/jxia622/3d-ultrasound-tracking.git
cd 3d-ultrasound-tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install .
ulm3d --demo --output demo.npz
```

The demo generates two synthetic branches with 24 observations each. Sliding a ten-frame window along each branch gives 15 segments per branch.

```text
48 detections | 30 candidates | 30 accepted | 331 occupied voxels
```

## Input and output

Pass one acquisition window and one frequency band per file. Use a common physical origin at the corner of the reconstruction grid. Store positions in **XYZ millimeters** and supply one integer frame number per detection, sorted by frame. Multiple detections can share a frame.

```python
import numpy as np
from ulm3d import accumulate, track

with np.load("detections.npz") as data:
    tracks = track(data["xyz_mm"], data["frame"], gate_mm=2.5)

index, votes = accumulate(tracks.coefficients, shape_zyx=(382, 348, 512), pitch_mm=0.05)
z, y, x = np.unravel_index(index, (382, 348, 512))
xz = np.zeros((382, 512), dtype=np.int64)
np.add.at(xz, (z, x), votes)  # Sum along Y without allocating the full grid
```

The equivalent command saves both fitted segments and the sparse grid.

```bash
ulm3d --input detections.npz --output tracks.npz --gate-mm 2.5 \
  --pitch-mm 0.05 --shape-zyx 382 348 512
```

| Array | Meaning |
| --- | --- |
| `xyz_mm`, `frame` | Inputs of shape (N, 3) and (N,). Keep gaps in the frame numbers. |
| `indices`, `start_frame` | Ten original row indices and the first frame for each accepted segment. |
| `coefficients` | Shape (M, 3, 3). Each segment stores XYZ vectors **a**, **b**, **c** for **a** + **b**t + **c**t² over t ∈ [−1, 1]. |
| `voxel_index`, `votes` | Sorted flat indices in C-order ZYX layout and the count at each occupied cell. |
| `shape_zyx`, `pitch_mm`, `gate_mm` | Output dimensions, isotropic cell width and maximum inter-frame distance. |

## How the reconstruction works

1. **Compensate motion upstream.** The study applied estimated translations to complex IQ before filtering and localization. [The Fourier resampler](src/ulm3d/motion.py) accepts a known offset in array-axis order. It samples the input at the output coordinate plus that offset, with 16 samples of reflection padding. The CLI starts at corrected localizations. Motion estimation, clutter filtering and localization are separate upstream steps.
2. **Link consecutive frames.** [Mutual nearest neighbors](src/ulm3d/tracking.py) enforce one-to-one matches. A 2.5 mm gate at 400 Hz corresponds to 1 m/s. Missing frames break a chain. Run bands and acquisition windows independently to preserve boundaries.
3. **Fit and screen each segment.** Fit a quadratic to every ten consecutive positions. Reject stationary fitted steps, turns above 45°, and consecutive changes in step length above half the mean fitted step length.
4. **Accumulate votes.** [Sample each curve](src/ulm3d/volume.py) at intervals of at most half a voxel. A segment votes once in each sampled cell, even if it returns to that cell. Samples outside the grid are omitted. Sum the counts across independent runs on the same grid.

The tracking approach follows [Zhang et al., section II.A.6](https://pmc.ncbi.nlm.nih.gov/articles/PMC13196464/). The sliding windows, consecutive-step checks and voxel counting rules describe this implementation.

## What the preview shows

The six-band reconstruction uses a separate 10% peak threshold per band and frame across 20 independent 500-volume windows. The camera looks down at about 12° as it circles the pooled 50 µm grid. Each projection uses light Gaussian smoothing, logarithmic brightness compression and a black-to-red-to-yellow-to-white hot colormap. Grid pitch describes sampling. Anatomical resolution and the identities of individual vessels have not been established.

The interactive preview steps through the same 168 rendered views as the GIF. Raw IQ, experimental localizations and individual trajectories remain outside this repository.

## Verification

In a reference run without frequency separation on the same acquisition, all 165,042 accepted segments across 20 windows matched the archived detection indices. Sparse voxel indices and counts matched exactly. The largest absolute difference in fitted coefficients was below 1.6 × 10⁻¹⁴ mm. This checks implementation consistency. The synthetic tests below run without research data.

```bash
python -m pip install ".[dev]"
ruff check src tests
pytest -q
```
