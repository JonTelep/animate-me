import numpy as np
import pytest

from animate_me.cleanup import fill_track, stabilize_limb_lengths
from animate_me.landmarks import LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST


def test_short_gap_is_interpolated():
    values = np.zeros((5, 1))
    values[0, 0] = 0.0
    values[4, 0] = 4.0
    valid = np.array([True, False, False, False, True])
    filled = fill_track(values, valid, max_gap=10)
    assert filled[2, 0] == pytest.approx(2.0)


def test_long_gap_holds_the_last_good_sample():
    values = np.zeros((5, 1))
    values[0, 0] = 0.0
    values[4, 0] = 4.0
    valid = np.array([True, False, False, False, True])
    filled = fill_track(values, valid, max_gap=2)
    assert filled[2, 0] == pytest.approx(0.0)


def test_limb_lengths_move_to_the_median():
    world = np.zeros((3, 33, 3))
    world[:, LEFT_SHOULDER] = (0.0, 0.0, 0.0)
    world[0, LEFT_ELBOW] = (1.0, 0.0, 0.0)
    world[1, LEFT_ELBOW] = (2.0, 0.0, 0.0)
    world[2, LEFT_ELBOW] = (3.0, 0.0, 0.0)
    world[:, LEFT_WRIST] = world[:, LEFT_ELBOW] + np.array([1.0, 0.0, 0.0])
    stabilized = stabilize_limb_lengths(world)
    lengths = np.linalg.norm(stabilized[:, LEFT_ELBOW] - stabilized[:, LEFT_SHOULDER], axis=1)
    assert np.allclose(lengths, 2.0)
    assert np.allclose(stabilized[:, LEFT_SHOULDER], 0.0)
