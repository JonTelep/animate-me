import numpy as np

from animate_me.coords import blender_to_mediapipe, mediapipe_to_blender


def test_roundtrip():
    original = np.array([[0.2, -0.5, 0.3], [-0.1, 0.4, -0.2]])
    assert np.allclose(blender_to_mediapipe(mediapipe_to_blender(original)), original)


def test_known_facing_pose_puts_the_nose_in_front_and_above():
    # Real Pose Landmarker world values for a person facing the camera.
    nose = mediapipe_to_blender([0.001, -0.600, -0.337])
    left_shoulder = mediapipe_to_blender([0.156, -0.467, -0.102])
    right_shoulder = mediapipe_to_blender([-0.182, -0.454, -0.147])
    assert left_shoulder[0] > right_shoulder[0]
    assert nose[2] > left_shoulder[2]
    assert nose[1] < left_shoulder[1]
