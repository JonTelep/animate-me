# animate-me

This repo turns a video of one person into a rigged 3D animation in Blender. Everything runs locally. There is no API key.

## When the user asks to animate a clip

1. From the repo root, install if needed: `python3 -m venv .venv && source .venv/bin/activate && pip install -e .`
2. Run `animate-me doctor`. If a check fails, follow the printed fix and stop if Blender, ffmpeg, or the Python packages are still missing.
3. Run `animate-me run VIDEO --out out/run`. Replace VIDEO with the path the user gave.
4. If the user has no clip, run `animate-me fetch-sample --out examples/sample.mp4` and then animate that file. Tell them the sample is "Jumping Jacks" by Paul Sandburg Fitness, CC BY 3.0.
5. If the run exits 0, reply with `preview.mp4`, `animate_me.blend`, `animate_me.glb`, and `animate_me.bvh`, plus the mapping confidence line.
6. If the run exits 2, mapping confidence is below the threshold and Blender did not bake. Show `mapping.png` to the user, include the text summary, and ask whether to bake. Do not pass `--yes` unless they already approved. After approval, run `animate-me bake OUT_DIR` (this does not track the video again) and then send the baked paths.
7. For a long video, pass `--max-seconds` so the preview stays short. Use `--no-render` only when the user does not want a preview.

## Commands

```bash
animate-me doctor
animate-me fetch-sample --out examples/sample.mp4
animate-me run ./clip.mp4 --out out/run
animate-me bake out/run
animate-me mcp
make local
```

`make local` serves the browser UI at http://127.0.0.1:8765. It is local only. Recording stays off until the dependency check passes. A low confidence score is shown in the page. Do not approve the bake for the user. Tell them what the mapping image says and wait.

`animate-me mcp` serves `animate_video` and `bake_animation` over stdio. `animate_video` arguments: `video_path` (required), `out_dir`, `max_seconds`, `no_render`, `min_confidence`, `force` or `confirm`, `target_rig`. A low score returns text and a PNG and does not bake. Show that image and ask. `bake_animation` takes `out_dir` from that call and does not track the video again.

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
