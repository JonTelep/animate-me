"""Command line entry point for animate-me."""

from __future__ import annotations

import argparse
import sys

from animate_me import AnimateError, __version__
from animate_me.doctor import run_doctor


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="animate-me",
        description="Turn a video of a person into a rigged 3D character animation in Blender.",
    )
    parser.add_argument("--version", action="version", version=f"animate-me {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="Estimate a pose and retarget it onto the mannequin.")
    run_parser.add_argument("video", help="Input video path.")
    run_parser.add_argument("--out", required=True, help="Directory for the blend, exports, and preview.")
    run_parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Use only the first N seconds. 0 means the whole file.",
    )
    run_parser.add_argument("--max-side", type=int, default=960, help="Longest side, in pixels, for pose estimation.")
    run_parser.add_argument("--fov", type=float, default=60.0, help="Assumed horizontal field of view, in degrees.")
    run_parser.add_argument("--root-scale", type=float, default=1.0, help="Scale estimated hip travel.")
    run_parser.add_argument("--width", type=int, default=640, help="Preview width.")
    run_parser.add_argument("--height", type=int, default=360, help="Preview height.")
    run_parser.add_argument("--samples", type=int, default=16, help="EEVEE samples for the preview.")
    run_parser.add_argument("--model", default=None, help="Path to a pose_landmarker .task file.")
    run_parser.add_argument("--blender", default=None, help="Blender executable. Overrides BLENDER_BIN.")
    run_parser.add_argument("--no-render", action="store_true", help="Write the files and skip the preview.")
    run_parser.add_argument("--still-only", action="store_true", help="Render one still instead of a video.")
    run_parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Bake automatically at or above this score. Default 0.80.",
    )
    run_parser.add_argument(
        "--yes",
        action="store_true",
        help="Bake even when mapping confidence is below the threshold.",
    )
    run_parser.add_argument(
        "--target-rig",
        default=None,
        help="Optional .json, .glb, or .gltf rig. Default is the built-in mannequin.",
    )

    bake_parser = commands.add_parser("bake", help="Bake a saved motion.json without tracking the video again.")
    bake_parser.add_argument("out", help="Directory that contains motion.json.")
    bake_parser.add_argument("--blender", default=None, help="Blender executable. Overrides BLENDER_BIN.")

    commands.add_parser("doctor", help="Check Blender, ffmpeg, and the Python dependencies.")

    fetch_parser = commands.add_parser("fetch-sample", help="Download a short CC BY sample clip.")
    fetch_parser.add_argument("--out", default="examples/sample.mp4", help="Where to write the trimmed mp4.")

    commands.add_parser("mcp", help="Serve an animate_video tool over stdio MCP.")

    args = parser.parse_args(argv)
    try:
        _dispatch(args)
    except AnimateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _dispatch(args) -> None:
    if args.command == "doctor":
        raise SystemExit(run_doctor())
    if args.command == "fetch-sample":
        from animate_me.fetch_sample import fetch_sample

        fetch_sample(args.out)
        return
    if args.command == "mcp":
        from animate_me.mcp_server import serve

        serve()
        return
    if args.command == "run":
        if args.no_render and args.still_only:
            raise AnimateError("Choose either --no-render or --still-only.")
        mode = "none" if args.no_render else "still" if args.still_only else "animation"
        from animate_me.doctor import import_numpy, require_ready

        require_ready(render=mode == "animation", blender_bin=args.blender, model_path=args.model)
        import_numpy()
        from animate_me.pipeline import run

        result = run(
            args.video,
            args.out,
            max_seconds=args.max_seconds,
            max_side=args.max_side,
            fov_degrees=args.fov,
            root_scale=args.root_scale,
            model_path=args.model,
            blender_bin=args.blender,
            render_mode=mode,
            width=args.width,
            height=args.height,
            samples=args.samples,
            min_confidence=args.min_confidence,
            force=args.yes,
            target_rig=args.target_rig,
        )
        if result.needs_confirmation:
            print(result.confirmation_text)
            raise SystemExit(2)
        print(result.summary())
        return
    if args.command == "bake":
        from animate_me.pipeline import bake

        result = bake(args.out, blender_bin=args.blender)
        print(result.summary())
        return
    raise AnimateError(f"Unknown command: {args.command}")
