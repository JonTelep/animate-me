---
description: Turn a video of a person into a rigged Blender animation
argument-hint: <video-path>
---

Animate the video in $ARGUMENTS with the animate-me pipeline.

1. If no path was given, ask for one, or run `animate-me fetch-sample --out examples/sample.mp4` and use that file. Credit Paul Sandburg Fitness, CC BY 3.0, when you use the sample.
2. Run `animate-me doctor` if Blender, ffmpeg, or the Python packages might be missing. Follow the printed fix. If the user wants the browser, run `make local` and give them http://127.0.0.1:8765. Do not approve a low-confidence bake unless they said yes.
3. Run `animate-me run VIDEO --out out/animate-me`.
4. If the command exits 0, reply with `preview.mp4`, `animate_me.blend`, `animate_me.glb`, and `animate_me.bvh`, and include the mapping confidence line.
5. If the command exits 2, confidence is too low to bake. Show `mapping.png` to the user, quote the summary, and ask whether to bake. Do not bake until they say yes. After they approve, run `animate-me bake out/animate-me` and then reply with the baked files.
6. Do not skip the preview unless the user asked to. Do not invent an API key. The pipeline is local.
