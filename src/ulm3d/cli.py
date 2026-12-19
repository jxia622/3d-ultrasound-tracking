"""Run one independent reconstruction from localizations or a synthetic example."""

import argparse
from pathlib import Path

import numpy as np

from .tracking import track
from .volume import accumulate


def _demo():
    # Two separated branches, each with 24 observations and 15 valid starts.
    t = np.arange(24, dtype=float)
    branches = [
        np.column_stack((12 + sign * (1 + 0.006 * t**2), 7 + 0.03 * t, 15 - 0.2 * t))
        for sign in (-1, 1)
    ]
    return np.stack(branches, axis=1).reshape(-1, 3), np.repeat(np.arange(24), 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use two synthetic branches")
    source.add_argument("--input", type=Path, help="NPZ with xyz_mm and frame")
    parser.add_argument("--output", type=Path, required=True, help="new NPZ file")
    parser.add_argument("--gate-mm", type=float, default=2.5)
    parser.add_argument("--pitch-mm", type=float, default=0.05)
    parser.add_argument("--shape-zyx", type=int, nargs=3, default=(382, 348, 512))
    args = parser.parse_args(argv)

    try:
        if args.demo:
            xyz, frame = _demo()
        else:
            with np.load(args.input, allow_pickle=False) as data:
                xyz, frame = data["xyz_mm"], data["frame"]
        tracks = track(xyz, frame, gate_mm=args.gate_mm)
        index, counts = accumulate(
            tracks.coefficients, shape_zyx=args.shape_zyx, pitch_mm=args.pitch_mm
        )
        with args.output.open("xb") as output:
            np.savez_compressed(
                output,
                indices=tracks.indices,
                start_frame=frame[tracks.indices[:, 0]],
                coefficients=tracks.coefficients,
                voxel_index=index,
                votes=counts,
                shape_zyx=args.shape_zyx,
                pitch_mm=args.pitch_mm,
                gate_mm=args.gate_mm,
            )
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))
    print(
        f"{len(frame)} detections | {tracks.candidates} candidates | "
        f"{len(tracks.indices)} accepted | {len(index)} occupied voxels"
    )
