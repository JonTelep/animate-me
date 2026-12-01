# animate-me

This repo turns a video of one person into a rigged 3D animation in Blender. Everything runs locally. There is no API key.

## When the user asks to animate a clip

1. From the repo root, install if needed: `python3 -m venv .venv && source .venv/bin/activate && pip install -e .`
2. Run `animate-me doctor`. If a check fails, follow the printed fix and stop if Blender, ffmpeg, or the Python packages are still missing.
3. Run `animate-me run VIDEO --out out/run`. Replace VIDEO with the path the user gave.
4. If the user has no clip, run `animate-me fetch-sample --out examples/sample.mp4` and then animate that file. Tell them the sample is "Jumping Jacks" by Paul Sandburg Fitness, CC BY 3.0.
5. Reply with the output paths. Always include `preview.mp4`, `animate_me.blend`, `animate_me.glb`, and `animate_me.bvh`.
6. For a long video, pass `--max-seconds` so the preview stays short. Use `--no-render` only when the user does not want a preview.

## Commands

```bash
animate-me doctor
animate-me fetch-sample --out examples/sample.mp4
animate-me run ./clip.mp4 --out out/run
animate-me mcp
```

`animate-me mcp` serves one tool, `animate_video`, over stdio. Arguments: `video_path` (required), `out_dir`, `max_seconds`, `no_render`.

## What a successful run writes

- `animate_me.blend`: posed mannequin
- `animate_me.glb` and `animate_me.fbx`: exports
- `animate_me.bvh`: Blender export of the posed armature
- `capture.bvh`: Python capture of the same motion (Z up, meters, XYZ Euler)
- `preview.mp4`, `preview.gif`, `still.png`

## Notes for the agent

- Do not invent an API key. The pose model downloads itself on first run.
- `animate-me run` and `animate_video` check Blender, ffmpeg (when rendering), Python, and the Python packages before opening the video. The error text matches `animate-me doctor`. Install what it names and run the command again.
- Blender must be on PATH, or set `BLENDER_BIN`.
- The character is a generated mannequin, not a likeness of the person.
- In-place motion is more reliable than walking across a room. Say so if the user expects perfect root travel.
