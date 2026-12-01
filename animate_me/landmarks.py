"""MediaPipe Pose Landmarker indices used by the retargeter.

The model returns 33 landmarks. "Left" and "right" are the person's left and
right, not the left and right of the image.
"""

from __future__ import annotations

NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

LANDMARK_COUNT = 33

# Chains whose lengths are pulled toward the clip median, root joint first.
# The root of each chain is not moved.
LIMB_CHAINS: tuple[tuple[int, ...], ...] = (
    (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX),
    (LEFT_WRIST, LEFT_PINKY),
    (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX),
    (RIGHT_WRIST, RIGHT_PINKY),
    (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, LEFT_FOOT_INDEX),
    (LEFT_ANKLE, LEFT_HEEL),
    (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, RIGHT_FOOT_INDEX),
    (RIGHT_ANKLE, RIGHT_HEEL),
)
