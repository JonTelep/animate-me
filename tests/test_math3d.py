import math

import numpy as np
import pytest

from animate_me.math3d import euler_xyz_matrix, frame_from_y_z, matrix_to_euler_xyz, unwrap_euler


def test_frame_is_right_handed_and_tracks_y():
    frame = frame_from_y_z((0.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    assert np.allclose(frame[:, 1], (0.0, 0.0, 1.0))
    assert np.allclose(frame[:, 2], (0.0, -1.0, 0.0))
    assert abs(np.linalg.det(frame) - 1.0) < 1e-6


def test_twist_does_not_flip_against_previous_frame():
    first = frame_from_y_z((0.0, 0.2, 1.0), (1.0, 0.0, 0.0))
    # The opposite X hint describes the same bone with a 180 degree twist.
    second = frame_from_y_z((0.0, 0.2, 1.0), (-1.0, 0.0, 0.0), previous=first)
    assert np.dot(first[:, 0], second[:, 0]) > 0.9


@pytest.mark.parametrize(
    "angles",
    [
        (0.0, 0.0, 0.0),
        (0.4, -0.3, 0.2),
        (-1.2, 0.5, 0.7),
        (0.2, 1.2, -0.8),
        (-0.5, -0.4, 1.5),
    ],
)
def test_euler_xyz_roundtrip(angles):
    matrix = euler_xyz_matrix(*angles)
    recovered = matrix_to_euler_xyz(matrix)
    assert np.allclose(euler_xyz_matrix(*recovered), matrix, atol=1e-6)


def test_unwrap_stays_close_without_changing_rotation():
    previous = (0.1, -0.2, 3.0)
    jumped = (0.1, -0.2, 3.0 - 2.0 * math.pi)
    unwrapped = unwrap_euler(jumped, previous)
    assert abs(unwrapped[2] - previous[2]) < 0.2
    assert np.allclose(euler_xyz_matrix(*unwrapped), euler_xyz_matrix(*jumped), atol=1e-6)
