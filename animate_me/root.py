"""Estimate hip travel from the image.

MediaPipe world landmarks are recentered on the hips every frame, so they do
not contain a walk across the room. Horizontal and vertical travel come from
how the hip center moves in the image, scaled by the shoulder width (a known
length in meters over a measured length in pixels). Depth comes from the
change in that pixel width and an assumed horizontal field of view.
"""

from __future__ import annotations

import math

import numpy as np

from animate_me.landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER


def estimate_root(world, image_xy, width: int, height: int, fov_degrees: float = 60.0) -> np.ndarray:
    """Return a root delta in Blender meters, shape (frames, 3).

    Frame 0 is the origin. +X follows image-right (the character's left when
    they face the camera). +Z is up. +Y is away from the camera.
    ``width`` and ``height`` are accepted so callers pass the real frame size;
    ``height`` is unused because vertical pixels are scaled by the shoulder
    measurement rather than by a vertical field of view.
    """
    del height  # vertical scale comes from the shoulder, not from a vertical FOV
    world = np.asarray(world, dtype=np.float64)
    image_xy = np.asarray(image_xy, dtype=np.float64)
    frames = len(world)
    roots = np.zeros((frames, 3), dtype=np.float64)
    if frames == 0:
        return roots

    shoulder_px = np.linalg.norm(image_xy[:, LEFT_SHOULDER] - image_xy[:, RIGHT_SHOULDER], axis=1)
    shoulder_px = np.maximum(shoulder_px, 1.0)
    shoulder_m = np.linalg.norm(world[:, LEFT_SHOULDER] - world[:, RIGHT_SHOULDER], axis=1)
    shoulder_m = np.maximum(shoulder_m, 0.05)
    meters_per_pixel = shoulder_m / shoulder_px
    hip_px = 0.5 * (image_xy[:, LEFT_HIP] + image_xy[:, RIGHT_HIP])

    half_fov = math.radians(float(fov_degrees)) * 0.5
    tan_half = math.tan(half_fov) if half_fov > 1e-4 else 1e-4
    camera_distance = meters_per_pixel * float(width) / (2.0 * tan_half)
    reference_hip = hip_px[0]
    reference_distance = camera_distance[0]

    delta = hip_px - reference_hip
    roots[:, 0] = delta[:, 0] * meters_per_pixel
    roots[:, 2] = -delta[:, 1] * meters_per_pixel
    roots[:, 1] = camera_distance - reference_distance
    return roots
