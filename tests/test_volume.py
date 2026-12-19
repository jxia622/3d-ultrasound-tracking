import numpy as np
import pytest

from ulm3d import accumulate, compensate
from ulm3d.cli import main


def test_one_vote_per_segment_even_on_reentry():
    # x(t) = 0.25 + 2t² visits x=2 twice. A second segment votes independently.
    c = np.array([[[0.25, 1.5, 2.5], [0, 0, 0], [2, 0, 0]]] * 2)
    index, votes = accumulate(c, shape_zyx=(3, 2, 4), pitch_mm=1)
    np.testing.assert_array_equal(index, [20, 21, 22])
    np.testing.assert_array_equal(votes, [2, 2, 2])


def test_exclude_out_of_bounds_without_wrapping():
    c = np.array([[[1, 0, 0], [3, 0, 0], [0, 0, 0]]])
    index, votes = accumulate(c, shape_zyx=(1, 1, 2), pitch_mm=1)
    np.testing.assert_array_equal(index, [0, 1])
    np.testing.assert_array_equal(votes, [1, 1])


def test_empty_grid_and_invalid_pitch():
    empty = np.empty((0, 3, 3))
    assert accumulate(empty)[0].size == 0
    with pytest.raises(ValueError, match="pitch"):
        accumulate(empty, pitch_mm=0)


def test_complex_pull_sign_and_axis_order():
    iq = np.zeros((24, 26, 32), complex)
    iq[10, 12, 15] = 1 + 2j
    expected = np.zeros_like(iq)
    expected[9, 14, 12] = 1 + 2j
    np.testing.assert_allclose(compensate(iq, [1, -2, 3]), expected, atol=1e-12)


def test_demo_and_overwrite_protection(tmp_path):
    output = tmp_path / "demo.npz"
    args = ["--demo", "--output", str(output)]
    main(args)
    with np.load(output) as result:
        assert result["indices"].shape == (30, 10)
        assert result["votes"].size > 0
    with pytest.raises(SystemExit):
        main(args)


def test_npz_cli(tmp_path):
    source = tmp_path / "in.npz"
    output = tmp_path / "out.npz"
    np.savez(source, xyz_mm=np.arange(30).reshape(10, 3) / 10, frame=np.arange(10) + 5)
    main(["--input", str(source), "--output", str(output)])
    with np.load(output) as result:
        np.testing.assert_array_equal(result["start_frame"], [5])
