---
name: animate-me
description: Turn a video of a person into a rigged 3D character animation in Blender. Use when the user asks to animate themselves, retarget a clip, drive a mannequin from video, or run animate-me.
---

# animate-me

animate-me reads a video of one person and writes a Blender animation on a generated humanoid rig. It runs locally. Pose estimation is MediaPipe. Blender is headless. No API key is required.

## Steps

1. Work from the repository root.
2. If `animate-me` is not on PATH, create a venv and install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

3. Run `animate-me doctor`. Apply the printed fix for anything that fails. Blender 4.0+, ffmpeg, and `libegl1` are the usual gaps. For the browser UI, run `make local` and open the printed `http://127.0.0.1:8765` URL. Recording is disabled until that same check passes. If the page asks to approve a low-confidence mapping, show the image and wait for the user. Do not click Approve for them.
4. Run the clip the user named:

```bash
animate-me run ./clip.mp4 --out out/run
```

5. If they did not give a video, download the sample and use it:

```bash
animate-me fetch-sample --out examples/sample.mp4
animate-me run examples/sample.mp4 --out out/sample
```

Tell them the sample is "Jumping Jacks" by Paul Sandburg Fitness, CC BY 3.0.

6. Read the result before you tell the user the animation is done.

- If confidence is high, the command bakes and prints one mapping line (score, height ratio, worst joint). Report `preview.mp4`, `animate_me.blend`, `animate_me.glb`, and `animate_me.bvh`. Also mention `preview.gif` and `still.png` when they were written.
- If confidence is low, the command does not bake. It prints a summary and writes `mapping.png`, and the process exits with status 2. Show that image to the user and ask whether to bake onto the target rig. Do not bake until they say yes.
- If they approve, run `animate-me bake OUT_DIR`. That uses the saved `motion.json` and does not track the video again. Then report the baked files.
- MCP `animate_video` returns the same choice. A low score includes text plus an image. Show the image and ask. On approval, call `bake_animation` with that `out_dir`. `force` or `confirm` true bakes in the first call anyway. Use that only when the user already approved.

## Flags

- `--max-seconds 8` keeps a long video short. Default `0` uses the whole file.
- `--no-render` skips the preview and still writes the 3D files.
- `--still-only` renders one frame.
- `--fov` and `--root-scale` adjust estimated travel. Default field of view is 60 degrees.
- `--min-confidence 0.80` is the auto-bake threshold. `--yes` bakes even when the score is lower.
- `--target-rig path.json` scores against that rig instead of the mannequin. `.glb` and `.gltf` work. `.fbx` does not, at this step.

## If it fails

- "Video not found": ask for a real path.
- "No person was tracked": the body has to stay in frame. Ask for a clearer full-body clip.
- Missing dependency: the error lists what to install, the same text as `animate-me doctor`. The video is not opened. Install it and run again. A check that failed at startup is run again on the next call.
- The pose model downloads on first run to `~/.cache/animate-me/`. A failed download usually means the network is blocked. `ANIMATE_ME_MODEL` can point at a local `pose_landmarker_full.task`.

## What not to promise

The character is a generic mannequin, not a likeness. Hands do not have fingers. Feet can slide. Walking across a room is approximate because the pose model recenters on the hips every frame.
