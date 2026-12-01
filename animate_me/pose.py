"""Read a video and estimate a 3D pose for every frame.

The estimator is MediaPipe Pose Landmarker (the full BlazePose model). It
runs on CPU, returns 33 world landmarks in meters, and does not call a
network at inference time. The model file is downloaded once on first use.
Its license is Apache 2.0.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from animate_me import AnimateError

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


@dataclass
class PoseSequence:
    fps: float
    width: int
    height: int
    world: np.ndarray
    image_xy: np.ndarray
    visibility: np.ndarray
    detected: np.ndarray
    times: np.ndarray


def default_model_path() -> Path:
    override = os.environ.get("ANIMATE_ME_MODEL")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "animate-me" / "pose_landmarker_full.task"


def ensure_model(path: Path | None = None) -> Path:
    dest = Path(path) if path else default_model_path()
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading the pose model (about 9 MB) to {dest}", flush=True)
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "animate-me/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise AnimateError(
            f"Could not download the pose model from {MODEL_URL} ({exc}). "
            "Check the network, or set ANIMATE_ME_MODEL to a local pose_landmarker_full.task file."
        ) from exc
    if temporary.stat().st_size < 1_000_000:
        temporary.unlink(missing_ok=True)
        raise AnimateError("The downloaded pose model looks incomplete. Delete it and run again.")
    temporary.replace(dest)
    return dest


def extract_poses(video, model_path: Path | None = None, max_seconds: float = 0.0, max_side: int = 960) -> PoseSequence:
    os.environ.setdefault("GLOG_minloglevel", "2")
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise AnimateError(
            "Pose estimation needs mediapipe, opencv, and numpy. Run: pip install -e ."
        ) from exc
    except OSError as exc:
        raise AnimateError(
            "MediaPipe failed to load a system library "
            f"({exc}). On Debian or Ubuntu, install it with: sudo apt install libegl1 libgl1"
        ) from exc

    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise AnimateError(f"Could not open video: {video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps < 1.0 or fps > 240.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    model = ensure_model(model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    worlds: list[np.ndarray] = []
    images: list[np.ndarray] = []
    visibilities: list[np.ndarray] = []
    detected: list[bool] = []
    times: list[float] = []
    frame_index = 0
    last_timestamp = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            time_s = frame_index / fps
            if max_seconds and time_s >= max_seconds:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small = _fit(rgb, max_side)
            small = np.ascontiguousarray(small)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
            timestamp = int(round(frame_index * 1000.0 / fps))
            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1
            last_timestamp = timestamp
            result = landmarker.detect_for_video(mp_image, timestamp)
            world = np.zeros((33, 3), dtype=np.float64)
            image_xy = np.zeros((33, 2), dtype=np.float64)
            visibility = np.zeros((33,), dtype=np.float64)
            found = bool(result.pose_world_landmarks)
            if found:
                world_landmarks = result.pose_world_landmarks[0]
                image_landmarks = result.pose_landmarks[0]
                for joint in range(33):
                    point = world_landmarks[joint]
                    image_point = image_landmarks[joint]
                    world[joint] = (point.x, point.y, point.z)
                    image_xy[joint] = (image_point.x * width, image_point.y * height)
                    visibility[joint] = float(getattr(image_point, "visibility", 0.0) or 0.0)
            worlds.append(world)
            images.append(image_xy)
            visibilities.append(visibility)
            detected.append(found)
            times.append(time_s)
            frame_index += 1
            if frame_index == 1 or frame_index % 20 == 0:
                print(f"Tracked {frame_index} frames", flush=True)
    finally:
        cap.release()
        landmarker.close()

    if not worlds:
        raise AnimateError(f"The video has no readable frames: {video}")
    print(f"Tracked {len(worlds)} frames, {sum(detected)} with a pose", flush=True)
    return PoseSequence(
        fps=fps,
        width=width,
        height=height,
        world=np.stack(worlds),
        image_xy=np.stack(images),
        visibility=np.stack(visibilities),
        detected=np.asarray(detected, dtype=bool),
        times=np.asarray(times, dtype=np.float64),
    )


def _fit(frame: np.ndarray, max_side: int) -> np.ndarray:
    import cv2

    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side or max_side <= 0:
        return frame
    scale = max_side / float(longest)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
