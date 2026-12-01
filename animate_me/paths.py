"""Filesystem locations that do not need the scientific stack."""

from __future__ import annotations

import os
from pathlib import Path


def default_model_path() -> Path:
    override = os.environ.get("ANIMATE_ME_MODEL")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "animate-me" / "pose_landmarker_full.task"
