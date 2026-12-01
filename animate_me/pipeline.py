"""Run pose estimation, retargeting, and the headless Blender step."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from animate_me import AnimateError, __version__
from animate_me.binaries import find_blender, find_ffmpeg
from animate_me.doctor import import_numpy, require_ready

_BLENDER_SCRIPT = Path(__file__).resolve().parent / "blender" / "apply_motion.py"


@dataclass
class RunResult:
    out_dir: Path
    frames: int
    fps: float
    detected_frames: int
    outputs: dict[str, Path]
    needs_confirmation: bool = False
    confidence_line: str = ""
    confirmation_text: str = ""

    def summary(self) -> str:
        if self.needs_confirmation:
            return self.confirmation_text
        lines = []
        if self.confidence_line:
            lines.append(self.confidence_line)
        lines.append(
            f"Animated {self.frames} frames at {self.fps:.0f} fps "
            f"({self.detected_frames} frames had a detected pose)."
        )
        lines.append("Outputs:")
        for name, path in self.outputs.items():
            lines.append(f"  {name}: {path}")
        return "\n".join(lines)


def run(
    video,
    out_dir,
    max_seconds: float = 0.0,
    max_side: int = 960,
    fov_degrees: float = 60.0,
    root_scale: float = 1.0,
    model_path: str | None = None,
    blender_bin: str | None = None,
    render_mode: str = "animation",
    width: int = 640,
    height: int = 360,
    samples: int = 16,
    min_confidence: float | None = None,
    force: bool = False,
    target_rig: str | None = None,
) -> RunResult:
    if render_mode not in {"animation", "still", "none"}:
        raise AnimateError(f"Unknown render mode: {render_mode}")
    if min_confidence is not None and not 0.0 <= float(min_confidence) <= 1.0:
        raise AnimateError("min_confidence must be between 0 and 1.")
    # Fail before the file is stated or opened, and again if a package import breaks.
    require_ready(render=render_mode == "animation", blender_bin=blender_bin, model_path=model_path)
    np = import_numpy()
    if min_confidence is None:
        from animate_me.confidence import DEFAULT_MIN_CONFIDENCE

        min_confidence = DEFAULT_MIN_CONFIDENCE

    video_path = Path(video)
    if not video_path.is_file():
        raise AnimateError(f"Video not found: {video_path}")

    from animate_me.bvh import write_bvh
    from animate_me.cleanup import fill_landmarks, stabilize_limb_lengths
    from animate_me.coords import mediapipe_to_blender
    from animate_me.pose import extract_poses
    from animate_me.retarget import bone_frames
    from animate_me.root import estimate_root
    from animate_me.skeleton import rest_bones
    from animate_me.smooth import smooth_sequence

    sequence = extract_poses(
        video_path,
        model_path=Path(model_path) if model_path else None,
        max_seconds=max_seconds,
        max_side=max_side,
    )
    detected_count = int(np.count_nonzero(sequence.detected))
    if detected_count < 3:
        raise AnimateError(
            "No person was tracked in enough frames. Use a clip with one full body in view, "
            "facing the camera, for at least a few seconds."
        )
    missed = 1.0 - detected_count / len(sequence.detected)
    if missed > 0.2:
        _log(f"Warning: {missed:.0%} of frames had no pose and were filled from nearby frames.")

    render_fps = max(1, int(round(sequence.fps)))
    max_gap = max(1, int(round(0.4 * sequence.fps)))
    valid = sequence.detected[:, None] & (sequence.visibility >= 0.35)
    world, image_xy = fill_landmarks(sequence.world, sequence.image_xy, valid, max_gap)
    world = smooth_sequence(world, sequence.fps, min_cutoff=1.15, beta=0.45)
    image_xy = smooth_sequence(image_xy, sequence.fps, min_cutoff=1.0, beta=0.3)
    world = stabilize_limb_lengths(world)
    roots = estimate_root(world, image_xy, sequence.width, sequence.height, fov_degrees)
    roots = smooth_sequence(roots, sequence.fps, min_cutoff=0.8, beta=0.45)
    roots = roots - roots[0]
    roots = roots * float(root_scale)
    travel = roots.max(axis=0) - roots.min(axis=0)
    _log(
        f"Estimated travel: sideways {travel[0]:.2f} m, depth {travel[1]:.2f} m, vertical {travel[2]:.2f} m"
    )

    blender_points = mediapipe_to_blender(world)
    frames: list[dict[str, np.ndarray]] = []
    previous = None
    for points in blender_points:
        current = bone_frames(points, previous)
        frames.append(current)
        previous = current

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bones = rest_bones()
    still_index = _still_index(frames)
    payload = {
        "version": __version__,
        "source": str(video_path),
        "fps": render_fps,
        "source_fps": float(sequence.fps),
        "coordinate_system": "Blender Z-up. The character faces -Y. +X is the character's left.",
        "rest": [bone.to_json() for bone in bones],
        "frames": [
            {
                "root": [float(v) for v in root],
                "bones": {name: _matrix_json(matrix) for name, matrix in pose.items()},
            }
            for pose, root in zip(frames, roots)
        ],
        "render": {
            "mode": render_mode,
            "width": int(width),
            "height": int(height),
            "samples": int(samples),
            "still_frame": still_index + 1,
        },
    }
    motion_path = out / "motion.json"
    motion_path.write_text(json.dumps(payload), encoding="utf-8")
    capture_path = out / "capture.bvh"
    write_bvh(capture_path, bones, frames, roots, render_fps)
    _log(f"Wrote {motion_path}")
    _log(f"Wrote {capture_path}")

    outputs: dict[str, Path] = {
        "motion": motion_path,
        "capture_bvh": capture_path,
    }
    report = _mapping_report(world, sequence.visibility, target_rig, min_confidence)
    confidence_path = out / "confidence.json"
    confidence_path.write_text(json.dumps(_confidence_payload(report), indent=2), encoding="utf-8")
    outputs["confidence"] = confidence_path
    _log(report.one_line())
    if not report.passed and not force:
        from animate_me.confidence import render_mapping

        mapping_path = out / "mapping.png"
        render_mapping(report, mapping_path)
        outputs["mapping"] = mapping_path
        _log(f"Wrote {mapping_path}")
        text = report.confirmation_text(out)
        return RunResult(
            out_dir=out,
            frames=len(frames),
            fps=float(render_fps),
            detected_frames=detected_count,
            outputs=outputs,
            needs_confirmation=True,
            confidence_line=report.one_line(),
            confirmation_text=text,
        )
    note = report.one_line()
    if force and not report.passed:
        note += " Baked because confirmation was forced."
    blender = blender_bin or find_blender()
    if not blender:
        raise AnimateError(
            "Blender was not found, so the motion files were written but the character was not built. "
            "Install Blender 4.0 or newer, or set BLENDER_BIN, then run the same command again."
        )
    _run_blender(blender, motion_path, out)
    for name, filename in (
        ("blend", "animate_me.blend"),
        ("glb", "animate_me.glb"),
        ("fbx", "animate_me.fbx"),
        ("bvh", "animate_me.bvh"),
    ):
        path = out / filename
        if path.is_file():
            outputs[name] = path
        else:
            raise AnimateError(f"Blender finished without writing {path.name}. See the Blender log above.")

    if render_mode == "animation":
        preview = out / "preview.mp4"
        gif = out / "preview.gif"
        still = out / "still.png"
        _encode_preview(out / "frames", render_fps, preview, gif, still, still_index + 1)
        outputs["preview"] = preview
        outputs["gif"] = gif
        outputs["still"] = still
    elif render_mode == "still":
        still = out / "still.png"
        if not still.is_file():
            raise AnimateError("Blender finished without writing still.png.")
        outputs["still"] = still
    return RunResult(
        out_dir=out,
        frames=len(frames),
        fps=float(render_fps),
        detected_frames=detected_count,
        outputs=outputs,
        confidence_line=note,
    )


def _still_index(frames: list[dict]) -> int:
    np = import_numpy()
    scores = []
    for pose in frames:
        left = float(pose["UpperArm.L"][2, 1])
        right = float(pose["UpperArm.R"][2, 1])
        scores.append(left + right)
    return int(np.argmax(scores))


def _matrix_json(matrix) -> list[list[float]]:
    return [[float(matrix[row, column]) for column in range(3)] for row in range(3)]


def _run_blender(blender: str, motion_path: Path, out_dir: Path) -> None:
    if not _BLENDER_SCRIPT.is_file():
        raise AnimateError(f"Blender script is missing: {_BLENDER_SCRIPT}")
    command = [
        blender,
        "--background",
        "--python",
        str(_BLENDER_SCRIPT),
        "--",
        str(motion_path),
        str(out_dir),
    ]
    _log("Starting Blender: " + " ".join(command[:4]) + " ...")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert process.stdout is not None
    lines: list[str] = []
    for line in process.stdout:
        lines.append(line)
        stripped = line.rstrip()
        if not stripped:
            continue
        interesting = (
            stripped.startswith("POSE")
            or stripped.startswith("EXPORT")
            or stripped.startswith("RENDER")
            or stripped.startswith("Saved")
            or stripped.startswith("WARN")
            or stripped.startswith("ERROR")
            or stripped.startswith("Traceback")
            or stripped.startswith("Fra:")
            or "Error" in stripped
            or "error:" in stripped
        )
        if interesting:
            print(stripped, file=sys.stderr, flush=True)
    code = process.wait()
    if code != 0:
        tail = "".join(lines[-40:])
        raise AnimateError(f"Blender exited with status {code}.\n{tail}")


def _encode_preview(frames_dir: Path, fps: int, preview: Path, gif: Path, still: Path, still_frame: int) -> None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AnimateError(
            "ffmpeg is required to encode the preview. The Blender file and exports are already written. "
            "Install ffmpeg and run the command again."
        )
    pattern = frames_dir / "frame_%04d.png"
    first = frames_dir / "frame_0001.png"
    if not first.is_file():
        raise AnimateError(f"Blender did not write a frame sequence in {frames_dir}")
    _run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(pattern),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(preview),
        ]
    )
    _run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-i",
            str(preview),
            "-vf",
            "fps=12,scale=480:-2:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse",
            str(gif),
        ]
    )
    source_still = frames_dir / f"frame_{still_frame:04d}.png"
    if not source_still.is_file():
        source_still = first
    shutil.copyfile(source_still, still)
    for png in frames_dir.glob("frame_*.png"):
        png.unlink()
    if frames_dir.is_dir() and not any(frames_dir.iterdir()):
        frames_dir.rmdir()


def _run_ffmpeg(command: list[str]) -> None:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = "\n".join((completed.stderr or "").splitlines()[-20:])
        raise AnimateError(f"ffmpeg failed.\n{tail}")


def bake(out_dir, blender_bin: str | None = None) -> RunResult:
    """Bake a motion.json that was saved by an earlier run. Does not read the video."""
    out = Path(out_dir)
    motion_path = out / "motion.json"
    if not motion_path.is_file():
        raise AnimateError(
            f"No saved motion at {motion_path}. Run animate-me on the video first. "
            "bake does not track the video again."
        )
    payload = json.loads(motion_path.read_text(encoding="utf-8"))
    render = payload.get("render") or {}
    render_mode = render.get("mode", "animation")
    require_ready(render=render_mode == "animation", blender_bin=blender_bin)
    frames = payload.get("frames") or []
    blender = blender_bin or find_blender()
    if not blender:
        raise AnimateError(
            "Blender was not found. Install Blender 4.0 or newer, or set BLENDER_BIN."
        )
    _run_blender(blender, motion_path, out)
    outputs: dict[str, Path] = {"motion": motion_path}
    for name, filename in (
        ("blend", "animate_me.blend"),
        ("glb", "animate_me.glb"),
        ("fbx", "animate_me.fbx"),
        ("bvh", "animate_me.bvh"),
    ):
        path = out / filename
        if path.is_file():
            outputs[name] = path
        else:
            raise AnimateError(f"Blender finished without writing {path.name}. See the Blender log above.")
    if render_mode == "animation":
        preview = out / "preview.mp4"
        gif = out / "preview.gif"
        still = out / "still.png"
        _encode_preview(out / "frames", int(payload.get("fps") or 30), preview, gif, still, int(render.get("still_frame") or 1))
        outputs["preview"] = preview
        outputs["gif"] = gif
        outputs["still"] = still
    elif render_mode == "still":
        still = out / "still.png"
        if not still.is_file():
            raise AnimateError("Blender finished without writing still.png.")
        outputs["still"] = still
    return RunResult(
        out_dir=out,
        frames=len(frames),
        fps=float(payload.get("fps") or 0),
        detected_frames=len(frames),
        outputs=outputs,
        confidence_line="Baked the saved motion without tracking the video again.",
    )


def _mapping_report(world, visibility, target_rig: str | None, min_confidence: float):
    from animate_me.confidence import assess_lengths, measure_source
    from animate_me.rigs import load_target_rig, mannequin_rig

    lengths, seen, jitter = measure_source(world, visibility)
    rig = load_target_rig(target_rig) if target_rig else mannequin_rig()
    return assess_lengths(
        lengths,
        rig.lengths,
        visibility=seen,
        jitter=jitter,
        threshold=min_confidence,
        target_name=rig.name,
    )


def _confidence_payload(report) -> dict:
    return {
        "score": report.score,
        "threshold": report.threshold,
        "passed": report.passed,
        "height_ratio": report.height_ratio,
        "source_height": report.source_height,
        "target_height": report.target_height,
        "worst_joint": report.worst_joint,
        "worst_error": report.worst_error,
        "target_name": report.target_name,
        "one_line": report.one_line(),
        "segments": [
            {
                "name": segment.name,
                "source_length": segment.source_length,
                "target_length": segment.target_length,
                "relative_error": segment.relative_error,
                "visibility": segment.visibility,
                "jitter": segment.jitter,
                "status": segment.status,
            }
            for segment in report.segments
        ],
    }


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
