# animate-me

Turn a video of a person into an animation on a rigged 3D character in Blender.

You record a wave, a punch, a dance, or a walk. animate-me estimates a 3D pose for every frame, smooths it, and retargets that motion onto a humanoid armature. The tool is meant to be driven from an AI coding agent. In Claude Code or OpenAI Codex you can say "animate me using ./clip.mp4", and the agent runs the pipeline and returns the files.

![A jumping jack in the source video, and the same pose on the generated mannequin](docs/demo.png)

![Preview of the retargeted jumping jack](docs/preview.gif)

The clip above is a real exercise video, not a drawn pose. Source: "Jumping Jacks" by Paul Sandburg Fitness, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jumping_Jacks-GcfADxQr0kI.webm).

## Install

Python 3.10 or newer, Blender 4.0 or newer, and ffmpeg. On Debian or Ubuntu:

```bash
sudo apt install blender ffmpeg libegl1 libgl1
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
animate-me doctor
```

`animate-me doctor` checks Python, MediaPipe, OpenCV, libEGL, ffmpeg, and Blender. Each missing piece is printed with a fix. The pose model (about 9 MB, Apache 2.0) downloads on the first run into `~/.cache/animate-me/`. Set `BLENDER_BIN` if the `blender` executable is not on `PATH`. Set `ANIMATE_ME_MODEL` to skip the download and use a local `.task` file.

## Local web UI

```bash
make install
make local
```

`make local` starts a server on `http://127.0.0.1:8765` and prints that URL. It does not listen on other interfaces. `make test` runs pytest.

The page checks the same dependencies as `animate-me doctor`. Recording stays disabled until they pass, and the install list is shown on the page. Record uses the browser camera. Stop, pick a rig, then animate. The clip is stored under `out/web/` and run through the same pipeline as the MCP tool.

The model menu always includes the built-in mannequin. Extra targets are files in `models/`:

- JSON: `{"name": "Hero", "bones": {"UpperArm.L": 0.3, "UpLeg.L": 0.44, "Torso": 0.5}}`. Lengths are meters. Missing bones keep the mannequin length. Names can also be Mixamo-style, such as `LeftArm`.
- glTF: `.glb` or `.gltf` whose joint node names match those bones. The joint translation length is the bone length.
- FBX is not read. Export glTF or write the JSON table.

A low mapping score shows the skeleton image and the mismatch summary, with Approve and bake or Cancel. Approve calls the saved-motion bake, so pose tracking does not run again. When the bake finishes, the page plays `animate_me.glb` in a Three.js viewer (pinned 0.170.0 from the jsDelivr CDN) and links the glTF, FBX, Blender, and BVH downloads.

## Quick start

```bash
animate-me fetch-sample --out examples/sample.mp4
animate-me run examples/sample.mp4 --out out/sample
```

Or with your own clip:

```bash
animate-me run ./clip.mp4 --out out/clip
```

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--max-seconds 8` | Use only the first N seconds. `0` means the whole file. |
| `--no-render` | Write the 3D files and skip the preview. |
| `--still-only` | Render one frame instead of a video. |
| `--fov 60` | Assumed horizontal field of view, in degrees, for root travel. |
| `--root-scale 1` | Scale the estimated hip travel. |

## Use it from Claude Code

This repo ships a skill at `.claude/skills/animate-me/SKILL.md` and a slash command at `.claude/commands/animate-me.md`. Open the repo in Claude Code and ask it to animate a clip. The skill tells the agent to run `animate-me doctor` when something is missing, then `animate-me run VIDEO --out out/run`, and to report the preview, the `.blend`, the `.glb`, and the `.bvh`.

## Use it from Codex

`AGENTS.md` gives Codex the same steps: install, doctor, run, and which files to hand back.

## MCP

Any harness that speaks MCP can start the stdio server:

```bash
animate-me mcp
```

It exposes one tool, `animate_video`, with `video_path`, optional `out_dir`, optional `max_seconds`, and optional `no_render`. On startup, and again on every call, the server checks Python 3.10 or newer, Blender (`BLENDER_BIN` or `PATH`), ffmpeg when a preview is requested, the pose model path, and imports of numpy, OpenCV, and MediaPipe (including a missing libEGL). If something is missing, the tool error lists what to install, using the same text as `animate-me doctor`, and the video is not opened. Installing a dependency and calling the tool again works in the same session. `animate-me run` runs those checks before it touches the file. A client config looks like this:

```json
{
  "mcpServers": {
    "animate-me": {
      "command": "animate-me",
      "args": ["mcp"]
    }
  }
}
```

## Outputs

A run writes these files into the output directory:

| File | What it is |
| --- | --- |
| `animate_me.blend` | The posed mannequin, keyframed. |
| `animate_me.glb` | glTF binary of the skinned character and the animation. |
| `animate_me.fbx` | FBX of the same scene. |
| `animate_me.bvh` | Motion exported by Blender from the posed armature. |
| `capture.bvh` | The same capture written in Python, before Blender runs. Z up, meters, XYZ Euler. |
| `preview.mp4` | EEVEE preview. |
| `preview.gif` | A smaller GIF of that preview. |
| `still.png` | The frame where the arms reach highest. |
| `motion.json` | Per-frame bone orientations. Useful if you want to inspect the solve. |

## Mapping confidence

Before Blender bakes, animate-me scores how well the body in the video matches the target rig. The default rig is the built-in mannequin. Pass `--target-rig` (or MCP `target_rig`) with a `.json`, `.glb`, or `.gltf` file to score against another character. Bone names can match the mannequin (`UpperArm.L`) or common aliases such as `LeftArm`.

The score divides each limb by the person's height and the character's height, so a taller or shorter person is not penalized. A large difference in those proportions lowers the score, and so do weak visibility and jitter. The default threshold is 0.80, which means the weighted proportion error is under about 20 percent and the landmarks are usable. Change it with `--min-confidence`.

At or above the threshold, the bake runs and the tool result includes one line: the score, the height ratio, and the worst joint. Below the threshold, Blender does not run. The command writes `mapping.png` and a text summary, and exits with status 2. Pass `--yes` to bake anyway. After you approve, `animate-me bake OUT_DIR` (or the MCP `bake_animation` tool) uses the saved `motion.json` and does not track the video again.

![Synthetic low confidence map: long arms on the source, mannequin on the right](docs/low-confidence-mapping.png)

Green bones match. Amber bones are stretched or compressed. Red bones are uncertain because tracking was weak.

## How it works

1. MediaPipe Pose Landmarker (the full BlazePose model, float16) runs locally on each frame and returns 33 world landmarks in meters. No API key and no GPU are required.
2. Dropped frames are filled. A One Euro filter smooths the landmarks. Limb lengths are pulled to the median length of the clip so the bone directions do not twitch.
3. Those directions become orientations for a humanoid skeleton. The character keeps its own proportions. Only the pose is copied.
4. MediaPipe's world landmarks are recentered on the hips, so travel through the room is estimated from the hip position in the image and an assumed camera field of view.
5. Blender, running headless, builds a mannequin, applies the motion, and writes the blend file, the exports, and the preview.

The mannequin is generated by `animate_me/blender/apply_motion.py`. It is a procedural rig with a pelvis, spine, chest, neck, head, clavicles, arms, hands, legs, and feet. There is no imported body scan and no proprietary mesh. The generated character is covered by the MIT license on this repository. The pose model is Google's MediaPipe model and stays under the Apache 2.0 license. It is downloaded, not vendored.

## Limitations

- One person, full body in frame, works best facing the camera. Profile shots, loose clothing, and occlusion make the landmarks worse.
- In-place motion (a wave, a punch, a jumping jack) is more reliable than a long walk. Root travel is an estimate, not a camera solve.
- Feet can slide or sink. There is no foot contact pass.
- Hands are one rigid shape. Fingers are not articulated, and there is no face performance beyond the head direction.
- The character is a generic mannequin, not a likeness.
- The preview uses EEVEE. A few seconds of video is comfortable. A long clip is slow. Use `--max-seconds` to keep a run short.
- Depth depends on `--fov` (default 60 degrees). If the hop or the walk looks too deep or too flat, change that value or `--root-scale`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover smoothing, landmark cleanup, the coordinate conversion, retargeting, root travel, BVH round trip, the doctor report, the CLI, and the MCP tool list. They do not launch Blender.

## License

MIT. See `LICENSE`.
