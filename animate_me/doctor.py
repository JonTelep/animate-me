"""Check that the machine can run the pipeline, and say how to fix it."""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from animate_me import AnimateError, __version__
from animate_me.binaries import command_version, find_blender, find_ffmpeg
from animate_me.paths import default_model_path

_PIP_FIX = "Run: pip install -e ."
_BLENDER_FIX = (
    "Install Blender 4.0 or newer and put it on PATH, or set BLENDER_BIN to the blender executable. "
    "https://www.blender.org/download/"
)
_FFMPEG_FIX = "Install ffmpeg and make sure it is on PATH. Debian/Ubuntu: sudo apt install ffmpeg"
_EGL_FIX = "On Debian or Ubuntu: sudo apt install libegl1 libgl1"
_PYTHON_FIX = "animate-me needs Python 3.10 or newer."


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    required: bool = True


def collect_checks(
    *,
    render: bool = True,
    blender_bin: str | None = None,
    model_path: str | None = None,
) -> list[Check]:
    """Check every dependency the pipeline needs.

    ``render`` makes ffmpeg required (the mp4 preview). Still-only and
    ``--no-render`` pass False.
    ``blender_bin`` is an explicit executable, the same value as ``--blender``.
    """
    return [
        _python_check(),
        _module_check("numpy", "numpy"),
        _module_check("opencv", "cv2"),
        _mediapipe_check(),
        _egl_check(),
        _ffmpeg_check(required=render),
        _blender_check(blender_bin),
        _model_check(model_path),
    ]


def require_ready(
    *,
    render: bool = True,
    blender_bin: str | None = None,
    model_path: str | None = None,
) -> None:
    """Raise AnimateError before any video is opened when a dependency is missing."""
    checks = collect_checks(render=render, blender_bin=blender_bin, model_path=model_path)
    failed = [check for check in checks if check.required and not check.ok]
    if failed:
        raise AnimateError(failure_message(checks))


def failure_message(checks: list[Check]) -> str:
    """Plain text of the required failures, using the same fix lines as doctor."""
    failed = [check for check in checks if check.required and not check.ok]
    lines = ["animate-me is missing required dependencies."]
    for check in failed:
        lines.append(f"{check.name}: {check.detail}")
        if check.fix:
            lines.append(f"fix: {check.fix}")
    return "\n".join(lines)


def import_numpy():
    """Import numpy, or raise AnimateError with the doctor fix text."""
    try:
        import numpy as np
    except ImportError as exc:
        raise AnimateError(f"numpy: not installed\nfix: {_PIP_FIX}") from exc
    return np


def format_report(checks: list[Check]) -> str:
    lines: list[str] = []
    for check in checks:
        mark = "ok" if check.ok else "fail"
        lines.append(f"[{mark}] {check.name}: {check.detail}")
        if not check.ok and check.fix:
            lines.append(f"       fix: {check.fix}")
    failed = [check for check in checks if check.required and not check.ok]
    lines.append("")
    if failed:
        lines.append(f"{len(failed)} required check(s) failed.")
    else:
        lines.append("All required checks passed.")
        lines.append("Next: animate-me fetch-sample --out examples/sample.mp4")
        lines.append("      animate-me run examples/sample.mp4 --out out/sample")
    return "\n".join(lines)


def run_doctor() -> int:
    checks = collect_checks()
    print(format_report(checks))
    failed = [check for check in checks if check.required and not check.ok]
    return 1 if failed else 0


def _python_check() -> Check:
    info = sys.version_info
    detail = ".".join(str(part) for part in info[:3])
    if (info[0], info[1]) >= (3, 10):
        return Check("Python", True, detail)
    return Check("Python", False, detail, _PYTHON_FIX)


def _module_check(label: str, module: str) -> Check:
    try:
        imported = importlib.import_module(module)
    except ImportError:
        return Check(label, False, "not installed", _PIP_FIX)
    version = getattr(imported, "__version__", "installed")
    return Check(label, True, str(version))


def _mediapipe_check() -> Check:
    try:
        imported = importlib.import_module("mediapipe")
    except ImportError:
        return Check("mediapipe", False, "not installed", _PIP_FIX)
    except OSError as exc:
        return Check(
            "mediapipe",
            False,
            f"failed to load ({exc})",
            _EGL_FIX,
        )
    return Check("mediapipe", True, getattr(imported, "__version__", "installed"))


def _egl_check() -> Check:
    try:
        ctypes.CDLL("libEGL.so.1")
    except OSError:
        return Check(
            "libEGL",
            False,
            "libEGL.so.1 was not found",
            f"MediaPipe needs it. {_EGL_FIX}",
        )
    return Check("libEGL", True, "libEGL.so.1")


def _binary_check(name: str, path: str | None, fix: str) -> Check:
    if not path:
        return Check(name, False, "not on PATH", fix)
    version = command_version(path)
    detail = f"{version or 'found'} ({path})"
    return Check(name, True, detail)


def _ffmpeg_check(*, required: bool) -> Check:
    path = find_ffmpeg()
    if not path:
        return Check("ffmpeg", False, "not on PATH", _FFMPEG_FIX, required=required)
    version = command_version(path)
    return Check("ffmpeg", True, f"{version or 'found'} ({path})", required=required)


def _blender_check(explicit: str | None) -> Check:
    if explicit:
        path = Path(explicit)
        if path.is_file() and os.access(path, os.X_OK):
            version = command_version(str(path))
            return Check("Blender", True, f"{version or 'found'} ({path})")
        return Check("Blender", False, f"not executable: {explicit}", _BLENDER_FIX)
    return _binary_check("Blender", find_blender(), _BLENDER_FIX)


def _model_check(explicit: str | None = None) -> Check:
    chosen = explicit or os.environ.get("ANIMATE_ME_MODEL")
    path = Path(chosen) if chosen else default_model_path()
    if path.is_file() and path.stat().st_size > 1_000_000:
        return Check("pose model", True, str(path), required=False)
    if chosen:
        return Check(
            "pose model",
            False,
            f"not found: {path}",
            "Point --model or ANIMATE_ME_MODEL at a pose_landmarker_full.task file, "
            "or unset it so the first run can download the model.",
            required=True,
        )
    return Check(
        "pose model",
        True,
        f"not downloaded yet; the first run saves it to {path}",
        required=False,
    )


def version_line() -> str:
    return f"animate-me {__version__}"
