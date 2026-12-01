"""Convert MediaPipe world landmarks into Blender coordinates.

Measured on Pose Landmarker world landmarks for a person facing the camera:

* +X is the person's left
* +Y is down
* +Z points away from the camera (the nose has a smaller Z than the shoulders)

Blender space for this project:

* +X is the character's left
* +Y points away from the camera (the character faces -Y)
* +Z is up
"""

from __future__ import annotations

import numpy as np


def mediapipe_to_blender(points):
    """Convert an array of shape (..., 3) from MediaPipe world space to Blender."""
    coords = np.asarray(points, dtype=np.float64)
    converted = np.empty_like(coords)
    converted[..., 0] = coords[..., 0]
    converted[..., 1] = coords[..., 2]
    converted[..., 2] = -coords[..., 1]
    return converted


def blender_to_mediapipe(points):
    """Inverse of :func:`mediapipe_to_blender`."""
    coords = np.asarray(points, dtype=np.float64)
    converted = np.empty_like(coords)
    converted[..., 0] = coords[..., 0]
    converted[..., 1] = -coords[..., 2]
    converted[..., 2] = coords[..., 1]
    return converted
