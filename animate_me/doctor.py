"""Check that the machine can run the pipeline, and say how to fix it."""

from __future__ import annotations

import ctypes
import importlib
import sys
from dataclasses import dataclass

from animate_me import __version__
from animate_me.binaries import command_version, find_blender, find_ffmpeg
from animate_me.pose import default_model_path


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    required: bool = True


def collect_checks() -> list[Check]:
    checks = [
        _python_check(),
        _module_check("numpy", "numpy"),
        _module_check("opencv", "cv2"),
        _mediapipe_check(),
        _egl_check(),
        _binary_check(
            "ffmpeg",
            find_ffmpeg(),
            "Install ffmpeg and make sure it is on PATH. Debian/Ubuntu: sudo apt install ffmpeg",
        ),
        _binary_check(
            "Blender",
            find_blender(),
            "Install Blender 4.0 or newer and put it on PATH, or set BLENDER_BIN to the blender executable. "
            "https://www.blender.org/download/",
        ),
        _model_check(),
    ]
    return checks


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
    major, minor = sys.version_info[:2]
    detail = sys.version.split()[0]
    if (major, minor) >= (3, 10):
        return Check("Python", True, detail)
    return Check(
        "Python",
        False,
        detail,
        "animate-me needs Python 3.10 or newer.",
    )


def _module_check(label: str, module: str) -> Check:
    try:
        imported = importlib.import_module(module)
    except ImportError:
        return Check(label, False, "not installed", "Run: pip install -e .")
    version = getattr(imported, "__version__", "installed")
    return Check(label, True, str(version))


def _mediapipe_check() -> Check:
    try:
        imported = importlib.import_module("mediapipe")
    except ImportError:
        return Check("mediapipe", False, "not installed", "Run: pip install -e .")
    except OSError as exc:
        return Check(
            "mediapipe",
            False,
            f"failed to load ({exc})",
            "On Debian or Ubuntu: sudo apt install libegl1 libgl1",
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
            "MediaPipe needs it. On Debian or Ubuntu: sudo apt install libegl1 libgl1",
        )
    return Check("libEGL", True, "libEGL.so.1")


def _binary_check(name: str, path: str | None, fix: str) -> Check:
    if not path:
        return Check(name, False, "not on PATH", fix)
    version = command_version(path)
    detail = f"{version or 'found'} ({path})"
    return Check(name, True, detail)


def _model_check() -> Check:
    path = default_model_path()
    if path.is_file() and path.stat().st_size > 1_000_000:
        return Check("pose model", True, str(path), required=False)
    return Check(
        "pose model",
        True,
        f"not downloaded yet; the first run saves it to {path}",
        required=False,
    )


def version_line() -> str:
    return f"animate-me {__version__}"
