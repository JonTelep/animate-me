"""Download a short, freely licensed clip so the pipeline can be demonstrated.

The source is "Jumping Jacks" by Paul Sandburg Fitness, CC BY 3.0, via
Wikimedia Commons. The download is trimmed to the window where the exercise
is clearly in frame. Attribution is required if you redistribute the clip
or a render made from it.
"""

from __future__ import annotations

import subprocess
import tempfile
import urllib.request
from pathlib import Path

from animate_me import AnimateError
from animate_me.binaries import find_ffmpeg

SAMPLE_URL = "https://upload.wikimedia.org/wikipedia/commons/f/f1/Jumping_Jacks-GcfADxQr0kI.webm"
SAMPLE_PAGE = "https://commons.wikimedia.org/wiki/File:Jumping_Jacks-GcfADxQr0kI.webm"
SAMPLE_TITLE = "Jumping Jacks"
SAMPLE_CREDIT = "Paul Sandburg Fitness"
SAMPLE_LICENSE = "CC BY 3.0"
SAMPLE_LICENSE_URL = "https://creativecommons.org/licenses/by/3.0/"
SAMPLE_START = 1.25
SAMPLE_DURATION = 3.0


def fetch_sample(dest, start: float = SAMPLE_START, duration: float = SAMPLE_DURATION) -> Path:
    dest = Path(dest)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AnimateError("ffmpeg is required to trim the sample clip. Install it, then run animate-me doctor.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SAMPLE_TITLE} ({SAMPLE_LICENSE}, {SAMPLE_CREDIT})", flush=True)
    print(SAMPLE_PAGE, flush=True)
    request = urllib.request.Request(SAMPLE_URL, headers={"User-Agent": "animate-me/0.1 (sample fetch)"})
    try:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.webm"
            with urllib.request.urlopen(request, timeout=180) as response, source.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
            command = [
                ffmpeg,
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                str(source),
                "-an",
                "-vf",
                "scale=960:-2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                str(dest),
            ]
            completed = subprocess.run(command, check=False, capture_output=True, text=True)
            if completed.returncode != 0:
                tail = "\n".join(completed.stderr.splitlines()[-20:])
                raise AnimateError(f"ffmpeg could not trim the sample clip.\n{tail}")
    except AnimateError:
        raise
    except OSError as exc:
        raise AnimateError(f"Could not download the sample clip ({exc}).") from exc
    print(f"Wrote {dest}", flush=True)
    print(f"Credit: {SAMPLE_TITLE} by {SAMPLE_CREDIT}, {SAMPLE_LICENSE} ({SAMPLE_LICENSE_URL})", flush=True)
    return dest
