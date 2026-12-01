import numpy as np

from animate_me.root import estimate_root


def _clip(shoulder_width_px, hip_shift):
    world = np.zeros((2, 33, 3))
    world[:, 11, 0] = 0.2
    world[:, 12, 0] = -0.2
    image = np.zeros((2, 33, 2))
    image[0, 11] = (500, 200)
    image[0, 12] = (400, 200)
    image[0, 23] = (460, 400)
    image[0, 24] = (440, 400)
    image[1, 11] = (500 + hip_shift[0] + shoulder_width_px / 2 - 50, 200 + hip_shift[1])
    image[1, 12] = (500 + hip_shift[0] - shoulder_width_px / 2 - 50, 200 + hip_shift[1])
    image[1, 23] = (450 + hip_shift[0], 400 + hip_shift[1])
    image[1, 24] = (450 + hip_shift[0], 400 + hip_shift[1])
    return world, image


def test_root_follows_the_hips_in_the_image():
    world, image = _clip(100, (50, -25))
    root = estimate_root(world, image, width=1000, height=800, fov_degrees=60)
    assert np.allclose(root[0], 0.0)
    # 50 px * (0.4 m / 100 px) = 0.2 m toward character left.
    assert root[1, 0] == pytest_approx(0.2)
    # 25 px upward is positive Z.
    assert root[1, 2] == pytest_approx(0.1)


def test_a_larger_body_in_frame_is_closer_to_the_camera():
    world, image = _clip(180, (0, 0))
    root = estimate_root(world, image, width=1000, height=800, fov_degrees=60)
    assert root[1, 1] < 0.0


def test_field_of_view_changes_depth_but_not_sideways_travel():
    world, image = _clip(160, (50, 0))
    narrow = estimate_root(world, image, width=1000, height=800, fov_degrees=40)
    wide = estimate_root(world, image, width=1000, height=800, fov_degrees=80)
    assert narrow[1, 0] == pytest_approx(wide[1, 0])
    assert narrow[1, 1] != pytest_approx(wide[1, 1])


def pytest_approx(value):
    import pytest

    return pytest.approx(value)
