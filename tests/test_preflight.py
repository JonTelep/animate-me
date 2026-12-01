"""Dependency failures must be reported before any video I/O."""

import importlib
import os
from pathlib import Path

import pytest

from animate_me import AnimateError
from animate_me.cli import main
from animate_me.doctor import import_numpy
from animate_me.mcp_server import handle
from animate_me.pipeline import run


class _VideoGuard:
    def __init__(self, monkeypatch, video: Path):
        self.video = str(video.resolve())
        self.events: list[tuple[str, object]] = []
        real_stat = os.stat

        def tracked_stat(path, *args, **kwargs):
            if _same(path, self.video):
                self.events.append(("stat", path))
            return real_stat(path, *args, **kwargs)

        real_open = Path.open

        def tracked_open(path_obj, *args, **kwargs):
            if _same(path_obj, self.video):
                self.events.append(("open", path_obj))
            return real_open(path_obj, *args, **kwargs)

        def extract_poses(*args, **kwargs):
            self.events.append(("pose", args[:1]))
            raise AssertionError("pose tracking started")

        monkeypatch.setattr(os, "stat", tracked_stat)
        monkeypatch.setattr(Path, "open", tracked_open)
        monkeypatch.setattr("animate_me.pose.extract_poses", extract_poses)

    def assert_untouched(self) -> None:
        assert self.events == []


def _same(path, video: str) -> bool:
    try:
        return os.path.abspath(path) == video
    except (TypeError, ValueError):
        return False


def _clip(tmp_path: Path) -> Path:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not-a-real-video")
    return video


def _tool_text(response: dict) -> str:
    assert response["result"]["isError"] is True
    return response["result"]["content"][0]["text"]


def _call(video: Path) -> dict:
    return handle(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "animate_video", "arguments": {"video_path": str(video)}},
        }
    )


def test_missing_blender_does_not_open_the_video(tmp_path, monkeypatch):
    video = _clip(tmp_path)
    guard = _VideoGuard(monkeypatch, video)
    monkeypatch.delenv("BLENDER_BIN", raising=False)
    monkeypatch.setattr("animate_me.doctor.find_blender", lambda: None)

    text = _tool_text(_call(video))

    assert "Blender" in text
    assert "BLENDER_BIN" in text
    assert "https://www.blender.org/download/" in text
    guard.assert_untouched()


def test_missing_mediapipe_does_not_open_the_video(tmp_path, monkeypatch):
    video = _clip(tmp_path)
    guard = _VideoGuard(monkeypatch, video)
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name == "mediapipe":
            raise ImportError("simulated missing mediapipe")
        return real_import(name)

    monkeypatch.setattr("animate_me.doctor.importlib.import_module", fake_import)

    text = _tool_text(_call(video))

    assert "mediapipe: not installed" in text
    assert "fix: Run: pip install -e ." in text
    guard.assert_untouched()


def test_old_python_does_not_open_the_video(tmp_path, monkeypatch):
    video = _clip(tmp_path)
    guard = _VideoGuard(monkeypatch, video)
    monkeypatch.setattr("animate_me.doctor.sys.version_info", (3, 9, 0, "final", 0))

    text = _tool_text(_call(video))

    assert "Python: 3.9.0" in text
    assert "fix: animate-me needs Python 3.10 or newer." in text
    guard.assert_untouched()


def test_missing_numpy_uses_the_doctor_fix_and_skips_the_video(tmp_path, monkeypatch):
    video = _clip(tmp_path)
    guard = _VideoGuard(monkeypatch, video)
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name == "numpy":
            raise ImportError("simulated missing numpy")
        return real_import(name)

    monkeypatch.setattr("animate_me.doctor.importlib.import_module", fake_import)

    text = _tool_text(_call(video))

    assert "numpy: not installed" in text
    assert "fix: Run: pip install -e ." in text
    assert "ModuleNotFoundError" not in text
    guard.assert_untouched()


def test_cli_and_pipeline_fail_before_video_io(tmp_path, monkeypatch, capsys):
    video = _clip(tmp_path)
    guard = _VideoGuard(monkeypatch, video)
    monkeypatch.delenv("BLENDER_BIN", raising=False)
    monkeypatch.setattr("animate_me.doctor.find_blender", lambda: None)

    with pytest.raises(AnimateError) as pipeline_error:
        run(video, tmp_path / "out")
    assert "Blender" in str(pipeline_error.value)
    assert "BLENDER_BIN" in str(pipeline_error.value)

    with pytest.raises(SystemExit) as cli_error:
        main(["run", str(video), "--out", str(tmp_path / "out")])
    assert cli_error.value.code == 1
    assert "BLENDER_BIN" in capsys.readouterr().err
    guard.assert_untouched()


def test_recheck_allows_blender_installed_mid_session(tmp_path, monkeypatch):
    from animate_me.doctor import Check

    video = tmp_path / "missing.mp4"
    seen = {"calls": 0}

    def finder():
        seen["calls"] += 1
        if seen["calls"] == 1:
            return None
        return "blender"

    # Only Blender flips. Other required checks stay green so a laptop without
    # ffmpeg or libEGL still proves the second call gets past preflight.
    monkeypatch.setattr("animate_me.doctor.find_blender", finder)
    monkeypatch.setattr("animate_me.doctor._python_check", lambda: Check("Python", True, "3.12.0"))
    monkeypatch.setattr("animate_me.doctor._module_check", lambda label, module: Check(label, True, "ok"))
    monkeypatch.setattr("animate_me.doctor._mediapipe_check", lambda: Check("mediapipe", True, "ok"))
    monkeypatch.setattr("animate_me.doctor._egl_check", lambda: Check("libEGL", True, "ok"))
    monkeypatch.setattr("animate_me.doctor._ffmpeg_check", lambda **kwargs: Check("ffmpeg", True, "ok"))
    monkeypatch.setattr(
        "animate_me.doctor._model_check",
        lambda *args, **kwargs: Check("pose model", True, "ok", required=False),
    )
    first = _tool_text(_call(video))
    assert "Blender" in first

    second = _tool_text(_call(video))
    assert "Video not found" in second
    assert seen["calls"] >= 2


def test_import_numpy_reports_the_install_fix(monkeypatch):
    import builtins
    import sys

    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "numpy":
            raise ImportError("no numpy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(AnimateError) as caught:
        import_numpy()
    assert "numpy: not installed" in str(caught.value)
    assert "pip install -e ." in str(caught.value)
