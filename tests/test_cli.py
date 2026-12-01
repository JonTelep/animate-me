from pathlib import Path

import pytest

import animate_me
from animate_me.cli import main
from animate_me.fetch_sample import SAMPLE_CREDIT, SAMPLE_LICENSE, SAMPLE_URL


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0


def test_missing_video_is_an_error(tmp_path):
    with pytest.raises(SystemExit) as caught:
        main(["run", str(tmp_path / "missing.mp4"), "--out", str(tmp_path / "out")])
    assert caught.value.code == 1


def test_sample_clip_is_credited():
    assert SAMPLE_URL.startswith("https://")
    assert SAMPLE_LICENSE == "CC BY 3.0"
    assert SAMPLE_CREDIT == "Paul Sandburg Fitness"
    script = Path(animate_me.__file__).resolve().parent / "blender" / "apply_motion.py"
    assert script.is_file()
