import numpy as np
import pytest

from ulm3d import track


def line(n=10):
    frame = np.arange(n)
    xyz = np.zeros((n, 3))
    xyz[:, 0] = 0.25 * frame
    return xyz, frame


def test_quadratic_recovers_coefficients_for_every_start():
    xyz, frame = line(12)
    xyz[:, 1] = 0.01 * frame**2
    result = track(xyz, frame)
    expected = np.arange(3)[:, None] + np.arange(10)
    np.testing.assert_array_equal(result.indices, expected)
    design = np.vander(np.linspace(-1, 1, 10), 3, increasing=True)
    np.testing.assert_allclose(design @ result.coefficients, xyz[expected], atol=1e-12)


def test_one_to_one_even_with_competing_detections():
    xyz, frame = line()
    xyz = np.vstack(([-0.1, 0, 0], xyz))
    result = track(xyz, np.r_[0, frame])
    np.testing.assert_array_equal(result.indices, [np.arange(1, 11)])


def test_gate_includes_boundary():
    xyz, frame = line()
    assert track(xyz, frame, gate_mm=0.25).candidates == 1
    assert track(xyz, frame, gate_mm=0.249).candidates == 0


def test_gap_breaks_chain():
    xyz, frame = line()
    frame[4:] += 1
    assert track(xyz, frame).indices.shape == (0, 10)


@pytest.mark.parametrize("n", [0, 1, 9])
def test_too_few_frames(n):
    result = track(*line(n))
    assert result.coefficients.shape == (0, 3, 3)
    assert result.candidates == 0


@pytest.mark.parametrize("stationary", [True, False])
def test_reject_stationary_or_reversal(stationary):
    xyz, frame = line()
    xyz[:, 0] = 1.0 if stationary else (frame - 4.0) ** 2 / 10
    result = track(xyz, frame)
    assert result.candidates == 1
    assert not len(result.indices)


def test_invalid_input():
    xyz, frame = line()
    with pytest.raises(ValueError, match="sorted"):
        track(xyz, frame[::-1].astype(np.uint16))
    with pytest.raises(ValueError, match="integers"):
        track(xyz, frame + 0.1)
    with pytest.raises(ValueError, match="gate_mm"):
        track(xyz, frame, gate_mm=0)
    xyz[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        track(xyz, frame)
