"""Map 3D landmarks in Blender space onto the mannequin skeleton.

Each bone gets a 3x3 world orientation. Column Y is where the bone should
point. The character keeps its own bone lengths; only directions are copied,
so a shorter or taller person still drives the same rig.
"""

from __future__ import annotations

import numpy as np

from animate_me.landmarks import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from animate_me.math3d import frame_from_y_x, frame_from_y_z, normalize

_BEND_FLOOR = 0.04  # meters of perpendicular offset before a joint counts as bent


def bone_frames(points, previous: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Return world orientation matrices keyed by bone name."""
    pts = np.asarray(points, dtype=np.float64)
    prev = previous or {}
    out: dict[str, np.ndarray] = {}

    left_hip = pts[LEFT_HIP]
    right_hip = pts[RIGHT_HIP]
    left_shoulder = pts[LEFT_SHOULDER]
    right_shoulder = pts[RIGHT_SHOULDER]
    mid_hip = 0.5 * (left_hip + right_hip)
    mid_shoulder = 0.5 * (left_shoulder + right_shoulder)
    lateral = left_hip - right_hip
    torso = mid_shoulder - mid_hip

    hips = _hips_frame(lateral, prev.get("Hips"))
    out["Hips"] = hips
    facing = hips[:, 2]
    backward = -facing

    out["Spine"] = frame_from_y_z(torso, facing, prev.get("Spine"))
    out["Chest"] = frame_from_y_x(torso, left_shoulder - right_shoulder, prev.get("Chest"))

    ear_mid = 0.5 * (pts[LEFT_EAR] + pts[RIGHT_EAR])
    neck_direction = ear_mid - mid_shoulder
    out["Neck"] = frame_from_y_x(neck_direction, pts[LEFT_EAR] - pts[RIGHT_EAR], prev.get("Neck"))
    out["Head"] = frame_from_y_z(neck_direction, pts[NOSE] - ear_mid, prev.get("Head"))

    out["Shoulder.L"] = frame_from_y_z(left_shoulder - mid_shoulder, facing, prev.get("Shoulder.L"))
    out["Shoulder.R"] = frame_from_y_z(right_shoulder - mid_shoulder, facing, prev.get("Shoulder.R"))

    _arm(out, prev, "L", pts, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, facing)
    _arm(out, prev, "R", pts, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, facing)
    _leg(out, prev, "L", pts, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX, backward, facing)
    _leg(out, prev, "R", pts, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX, backward, facing)
    return out


def _hips_frame(lateral, previous: np.ndarray | None) -> np.ndarray:
    """Yaw and hip roll from the hip line. Pitch stays in the spine, not the pelvis."""
    x_axis = normalize(lateral)
    if x_axis is None:
        x_axis = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    y_axis = up - x_axis * float(np.dot(up, x_axis))
    if float(np.linalg.norm(y_axis)) < 1e-6:
        y_axis = np.array([0.0, 0.0, 1.0])
    else:
        y_axis = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm < 1e-6:
        z_axis = np.array([0.0, -1.0, 0.0])
    else:
        z_axis = z_axis / z_norm
    frame = np.column_stack([x_axis, y_axis, z_axis])
    if previous is not None and float(np.dot(frame[:, 0], previous[:, 0])) < 0.0:
        frame = frame.copy()
        frame[:, 0] *= -1.0
        frame[:, 2] *= -1.0
    return frame


def _perp(vector, axis) -> np.ndarray | None:
    axis_n = normalize(axis)
    if axis_n is None:
        return None
    vec = np.asarray(vector, dtype=np.float64)
    projected = vec - axis_n * float(np.dot(vec, axis_n))
    if float(np.linalg.norm(projected)) < _BEND_FLOOR:
        return None
    return projected


def _arm(out, prev, side, pts, shoulder, elbow, wrist, index, pinky, facing):
    upper = f"UpperArm.{side}"
    fore = f"ForeArm.{side}"
    hand = f"Hand.{side}"
    upper_vec = pts[elbow] - pts[shoulder]
    fore_vec = pts[wrist] - pts[elbow]
    hand_vec = 0.5 * (pts[index] + pts[pinky]) - pts[wrist]
    bend = _perp(fore_vec, upper_vec)
    if bend is None and upper in prev:
        bend = prev[upper][:, 2]
    out[upper] = frame_from_y_z(upper_vec, facing if bend is None else bend, prev.get(upper))
    bend = _perp(hand_vec, fore_vec)
    z_hint = out[upper][:, 2] if bend is None else bend
    out[fore] = frame_from_y_z(fore_vec, z_hint, prev.get(fore))
    if float(np.linalg.norm(hand_vec)) < 0.02:
        hand_vec = fore_vec
    out[hand] = frame_from_y_z(hand_vec, out[fore][:, 2], prev.get(hand))


def _leg(out, prev, side, pts, hip, knee, ankle, heel, toe, backward, facing):
    thigh = f"UpLeg.{side}"
    shin = f"Leg.{side}"
    foot_name = f"Foot.{side}"
    toe_name = f"Toe.{side}"
    thigh_vec = pts[knee] - pts[hip]
    shin_vec = pts[ankle] - pts[knee]
    foot_vec = pts[toe] - pts[heel]
    bend = _perp(shin_vec, thigh_vec)
    out[thigh] = frame_from_y_z(thigh_vec, backward if bend is None else bend, prev.get(thigh))
    bend = _perp(pts[toe] - pts[ankle], shin_vec)
    out[shin] = frame_from_y_z(shin_vec, backward if bend is None else bend, prev.get(shin))
    up_hint = pts[ankle] - pts[heel]
    if float(np.linalg.norm(up_hint)) < 1e-4:
        up_hint = np.array([0.0, 0.0, 1.0])
    if float(np.linalg.norm(foot_vec)) < 1e-4:
        foot_vec = facing
    out[foot_name] = frame_from_y_z(foot_vec, up_hint, prev.get(foot_name))
    out[toe_name] = out[foot_name]
