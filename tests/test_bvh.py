import numpy as np
import pytest

from animate_me.bvh import parse_bvh, reconstruct, write_bvh
from animate_me.retarget import bone_frames
from animate_me.skeleton import rest_bones


def _standing():
    from tests.test_retarget import _standing as standing

    return standing()


def test_capture_roundtrip_keeps_arm_direction_and_root(tmp_path):
    points = _standing()
    points[13] = (0.28, -0.02, 1.78)
    points[15] = (0.30, -0.02, 2.05)
    points[17] = (0.34, 0.0, 2.10)
    points[19] = (0.28, -0.06, 2.12)
    pose = bone_frames(points)
    bones = rest_bones()
    root = np.array([0.1, -0.2, 0.05])
    path = tmp_path / "capture.bvh"
    write_bvh(path, bones, [pose, pose], [np.zeros(3), root], fps=30.0)
    text = path.read_text(encoding="utf-8")
    joints, root_name, motion, frame_time = parse_bvh(text)
    assert root_name == "Hips"
    assert motion.shape[0] == 2
    assert frame_time == pytest.approx(1.0 / 30.0, abs=1e-5)
    assert "ROOT Hips" in text
    assert "Frames: 2" in text

    world_rot, world_pos = reconstruct(joints, root_name, motion[1])
    direction = world_pos["ForeArm.L"] - world_pos["UpperArm.L"]
    direction = direction / np.linalg.norm(direction)
    assert np.dot(direction, pose["UpperArm.L"][:, 1]) > 0.999
    hips = next(bone for bone in bones if bone.name == "Hips")
    assert np.allclose(world_pos["Hips"], np.array(hips.head) + root, atol=1e-5)
    assert np.allclose(world_rot["UpperArm.L"], pose["UpperArm.L"], atol=1e-5)
