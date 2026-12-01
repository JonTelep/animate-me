import numpy as np

from animate_me.retarget import bone_frames
from animate_me.skeleton import rest_bones


def _standing():
    points = np.zeros((33, 3))

    def put(index, x, y, z):
        points[index] = (x, y, z)

    put(0, 0.0, -0.12, 1.65)
    put(7, 0.08, 0.02, 1.63)
    put(8, -0.08, 0.02, 1.63)
    put(11, 0.18, 0.0, 1.45)
    put(12, -0.18, 0.0, 1.45)
    put(13, 0.22, 0.03, 1.16)
    put(14, -0.22, 0.03, 1.16)
    put(15, 0.20, 0.05, 0.92)
    put(16, -0.20, 0.05, 0.92)
    put(17, 0.23, 0.06, 0.84)
    put(18, -0.23, 0.06, 0.84)
    put(19, 0.18, -0.02, 0.84)
    put(20, -0.18, -0.02, 0.84)
    put(23, 0.11, 0.0, 0.95)
    put(24, -0.11, 0.0, 0.95)
    put(25, 0.12, -0.03, 0.52)
    put(26, -0.12, -0.03, 0.52)
    put(27, 0.11, 0.0, 0.10)
    put(28, -0.11, 0.0, 0.10)
    put(29, 0.11, 0.05, 0.05)
    put(30, -0.11, 0.05, 0.05)
    put(31, 0.11, -0.14, 0.04)
    put(32, -0.11, -0.14, 0.04)
    return points


def test_every_bone_is_a_rotation():
    frames = bone_frames(_standing())
    for bone in rest_bones():
        matrix = frames[bone.name]
        assert matrix.shape == (3, 3)
        assert abs(np.linalg.det(matrix) - 1.0) < 1e-5
        assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)


def test_standing_pose_points_arms_down_and_face_forward():
    frames = bone_frames(_standing())
    assert frames["Hips"][2, 1] > 0.9
    assert frames["Hips"][1, 2] < -0.8
    assert frames["UpperArm.L"][2, 1] < -0.7
    assert frames["UpperArm.R"][2, 1] < -0.7
    assert frames["Head"][2, 1] > 0.7
    assert frames["UpLeg.L"][2, 1] < -0.8


def test_raising_the_left_arm_leaves_the_right_arm_down():
    points = _standing()
    points[13] = (0.28, -0.02, 1.78)
    points[15] = (0.30, -0.02, 2.05)
    points[17] = (0.34, 0.0, 2.10)
    points[19] = (0.28, -0.06, 2.12)
    frames = bone_frames(points)
    assert frames["UpperArm.L"][2, 1] > 0.7
    assert frames["UpperArm.R"][2, 1] < -0.5


def test_a_bow_bends_the_spine_and_keeps_the_hips_upright():
    points = _standing()
    shift = np.array([0.0, -0.35, -0.12])
    for index in (0, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20):
        points[index] = points[index] + shift
    frames = bone_frames(points)
    assert frames["Spine"][1, 1] < -0.35
    assert frames["Hips"][2, 1] > 0.9


def test_a_small_change_does_not_flip_twist():
    first = bone_frames(_standing())
    points = _standing()
    points[15, 0] += 0.02
    second = bone_frames(points, previous=first)
    for name, matrix in second.items():
        assert np.dot(matrix[:, 0], first[name][:, 0]) > 0.0
