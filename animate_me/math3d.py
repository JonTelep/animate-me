"""Vector frames and XYZ Euler rotations.

Quaternions are not required. Bone orientations are 3x3 matrices whose
columns are the local X, Y, and Z axes in world space. Column Y is the bone
direction from head to tail.
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-8


def as_vec(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def normalize(vector, eps: float = _EPS) -> np.ndarray | None:
    vector = as_vec(vector)
    length = float(np.linalg.norm(vector))
    if length < eps:
        return None
    return vector / length


def frame_from_y_z(y_axis, z_hint, previous: np.ndarray | None = None) -> np.ndarray:
    """Build a right-handed frame. Y follows ``y_axis``. Z follows ``z_hint``.

    When ``previous`` is set, the X axis is kept on the same side so the twist
    does not flip 180 degrees between frames.
    """
    y = normalize(y_axis)
    if y is None:
        if previous is not None:
            return previous.copy()
        y = np.array([0.0, 0.0, 1.0])
    hint = as_vec(z_hint)
    z = hint - y * float(np.dot(hint, y))
    if float(np.linalg.norm(z)) < _EPS:
        emergency = np.array([0.0, 0.0, 1.0]) if abs(float(y[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        z = emergency - y * float(np.dot(emergency, y))
    z = z / np.linalg.norm(z)
    x = np.cross(y, z)
    x_norm = np.linalg.norm(x)
    if x_norm < _EPS:
        if previous is not None:
            return previous.copy()
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = x / x_norm
    z = np.cross(x, y)
    z = z / np.linalg.norm(z)
    frame = np.column_stack([x, y, z])
    return _match_previous_twist(frame, previous)


def frame_from_y_x(y_axis, x_hint, previous: np.ndarray | None = None) -> np.ndarray:
    """Build a frame whose X axis follows ``x_hint`` and whose Y follows ``y_axis``."""
    y = normalize(y_axis)
    if y is None:
        if previous is not None:
            return previous.copy()
        y = np.array([0.0, 0.0, 1.0])
    hint = as_vec(x_hint)
    x = hint - y * float(np.dot(hint, y))
    if float(np.linalg.norm(x)) < _EPS:
        emergency = np.array([1.0, 0.0, 0.0]) if abs(float(y[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = emergency - y * float(np.dot(emergency, y))
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z_norm = np.linalg.norm(z)
    if z_norm < _EPS:
        return frame_from_y_z(y, np.array([0.0, -1.0, 0.0]), previous)
    z = z / z_norm
    y = np.cross(z, x)
    y = y / np.linalg.norm(y)
    frame = np.column_stack([x, y, z])
    return _match_previous_twist(frame, previous)


def _match_previous_twist(frame: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    if previous is None:
        return frame
    if float(np.dot(frame[:, 0], previous[:, 0])) < 0.0:
        frame = frame.copy()
        frame[:, 0] *= -1.0
        frame[:, 2] *= -1.0
    return frame


def euler_xyz_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic XYZ Euler angles to a rotation matrix: R = Rz @ Ry @ Rx."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def matrix_to_euler_xyz(matrix) -> tuple[float, float, float]:
    """Inverse of :func:`euler_xyz_matrix` for the range used by the BVH writer."""
    rotation = as_vec(matrix)
    sy = float(np.clip(-rotation[2, 0], -1.0, 1.0))
    cy = math.sqrt(max(0.0, 1.0 - sy * sy))
    if cy > 1e-6:
        rx = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
        ry = math.atan2(sy, cy)
        rz = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    else:
        rx = math.atan2(float(-rotation[0, 1]), float(rotation[1, 1]))
        ry = math.atan2(sy, cy)
        rz = 0.0
    return rx, ry, rz


def unwrap_euler(
    euler: tuple[float, float, float],
    previous: tuple[float, float, float] | None,
) -> tuple[float, float, float]:
    """Pick an equivalent XYZ Euler triple close to ``previous``."""
    if previous is None:
        return euler
    rx, ry, rz = euler
    candidates = ((rx, ry, rz), (rx + math.pi, math.pi - ry, rz + math.pi))
    best = candidates[0]
    best_distance = float("inf")
    turns = (-2.0 * math.pi, 0.0, 2.0 * math.pi)
    for base in candidates:
        for ox in turns:
            for oy in turns:
                for oz in turns:
                    current = (base[0] + ox, base[1] + oy, base[2] + oz)
                    distance = sum((current[i] - previous[i]) ** 2 for i in range(3))
                    if distance < best_distance:
                        best_distance = distance
                        best = current
    return best
