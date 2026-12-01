"""Fill dropped landmarks and keep limb lengths steady."""

from __future__ import annotations

import numpy as np

from animate_me.landmarks import LIMB_CHAINS


def fill_track(values, valid, max_gap: int) -> np.ndarray:
    """Fill invalid rows of ``values`` (frames, channels).

    Short gaps are linearly interpolated. Longer gaps hold the nearest valid
    sample so a multi-second dropout does not become a slow slide.
    """
    series = np.asarray(values, dtype=np.float64).copy()
    mask = np.asarray(valid, dtype=bool)
    count = len(series)
    index = 0
    while index < count:
        if mask[index]:
            index += 1
            continue
        start = index
        while index < count and not mask[index]:
            index += 1
        end = index
        gap = end - start
        left = start - 1 if start > 0 and mask[start - 1] else None
        right = end if end < count and mask[end] else None
        if gap <= max_gap and left is not None and right is not None:
            span = right - left
            for cursor in range(start, end):
                weight = (cursor - left) / span
                series[cursor] = (1.0 - weight) * series[left] + weight * series[right]
        elif left is not None:
            series[start:end] = series[left]
        elif right is not None:
            series[start:end] = series[right]
    return series


def fill_landmarks(world, image_xy, valid, max_gap: int):
    """Fill each landmark independently. ``valid`` has shape (frames, landmarks)."""
    filled_world = np.asarray(world, dtype=np.float64).copy()
    filled_image = np.asarray(image_xy, dtype=np.float64).copy()
    mask = np.asarray(valid, dtype=bool)
    for joint in range(filled_world.shape[1]):
        filled_world[:, joint] = fill_track(filled_world[:, joint], mask[:, joint], max_gap)
        filled_image[:, joint] = fill_track(filled_image[:, joint], mask[:, joint], max_gap)
    return filled_world, filled_image


def stabilize_limb_lengths(world) -> np.ndarray:
    """Move child joints along the current direction to the clip's median length.

    Shoulder and hip landmarks stay where the pose estimator put them. This
    only removes the length flicker that would otherwise show up as twitch
    in the bone directions.
    """
    points = np.asarray(world, dtype=np.float64).copy()
    for chain in LIMB_CHAINS:
        lengths = []
        for parent, child in zip(chain, chain[1:]):
            distances = np.linalg.norm(points[:, child] - points[:, parent], axis=1)
            lengths.append(float(np.median(distances)))
        for frame in range(len(points)):
            for (parent, child), length in zip(zip(chain, chain[1:]), lengths):
                delta = points[frame, child] - points[frame, parent]
                norm = float(np.linalg.norm(delta))
                if norm < 1e-6 or length < 1e-6:
                    continue
                points[frame, child] = points[frame, parent] + delta / norm * length
    return points
