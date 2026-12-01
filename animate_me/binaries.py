"""Locate Blender and ffmpeg on the machine."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def find_blender() -> str | None:
    override = os.environ.get("BLENDER_BIN")
    if override:
        path = Path(override)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    return shutil.which("blender")


def find_ffmpeg() -> str | None:
    override = os.environ.get("FFMPEG_BIN")
    if override:
        path = Path(override)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    return shutil.which("ffmpeg")


def command_version(binary: str) -> str | None:
    try:
        completed = subprocess.run(
            [binary, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (completed.stdout or completed.stderr or "").strip()
    if not text:
        return None
    return text.splitlines()[0].strip()
