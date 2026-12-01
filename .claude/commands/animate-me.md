---
description: Turn a video of a person into a rigged Blender animation
argument-hint: <video-path>
---

Animate the video in $ARGUMENTS with the animate-me pipeline.

1. If no path was given, ask for one, or run `animate-me fetch-sample --out examples/sample.mp4` and use that file. Credit Paul Sandburg Fitness, CC BY 3.0, when you use the sample.
2. Run `animate-me doctor` if Blender, ffmpeg, or the Python packages might be missing. Follow the printed fix.
3. Run `animate-me run VIDEO --out out/animate-me`.
4. Reply with the paths to `preview.mp4`, `animate_me.blend`, `animate_me.glb`, and `animate_me.bvh`.
5. Do not skip the preview unless the user asked to. Do not invent an API key. The pipeline is local.
