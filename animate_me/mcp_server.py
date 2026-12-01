"""A small stdio MCP server with one tool, animate_video.

The server speaks JSON-RPC over stdin and stdout. Logs stay on stderr so
they do not corrupt the protocol stream. It implements the subset of MCP
that Claude Code and other harnesses need: initialize, tools/list, and
tools/call.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from animate_me import AnimateError, __version__


def serve() -> None:
    # Validate before the first request so a broken install is visible immediately.
    # Tool calls check again, so installing Blender later in the same session works.
    _log_dependency_status()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue
        response = handle(message)
        if response is not None:
            _emit(response)


def handle(message: dict) -> dict | None:
    method = message.get("method", "")
    if method.startswith("notifications/"):
        return None
    request_id = message.get("id")
    if method == "initialize":
        _log_dependency_status()
        params = message.get("params") or {}
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "animate-me", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": [_animate_schema(), _bake_schema()]}}
    if method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in {"animate_video", "bake_animation"}:
            return _tool_error(request_id, f"Unknown tool: {name}")
        try:
            content = _animate(arguments) if name == "animate_video" else _bake(arguments)
        except AnimateError as exc:
            return _tool_error(request_id, str(exc))
        except Exception as exc:  # noqa: BLE001 - surface unexpected failures to the caller
            return _tool_error(request_id, f"{type(exc).__name__}: {exc}")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"content": content, "isError": False},
        }
    if request_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


def _animate(arguments: dict) -> list[dict]:
    video = arguments.get("video_path")
    if not video:
        raise AnimateError("video_path is required.")
    # Re-check on every call. Do this before importing the pipeline so a missing
    # numpy becomes the doctor message instead of ModuleNotFoundError, and before
    # the video path is opened.
    from animate_me.doctor import import_numpy, require_ready

    render = not bool(arguments.get("no_render"))
    require_ready(render=render)
    import_numpy()
    from animate_me.pipeline import run

    result = run(
        video,
        arguments.get("out_dir") or "out/animate-me",
        max_seconds=float(arguments.get("max_seconds") or 0.0),
        render_mode="none" if arguments.get("no_render") else "animation",
        min_confidence=_optional_float(arguments.get("min_confidence")),
        force=bool(arguments.get("force") or arguments.get("confirm")),
        target_rig=arguments.get("target_rig") or None,
    )
    return _content_for_result(result)


def _bake(arguments: dict) -> list[dict]:
    out_dir = arguments.get("out_dir")
    if not out_dir:
        raise AnimateError("out_dir is required. Use the directory from the animate_video call.")
    from animate_me.pipeline import bake

    result = bake(out_dir, blender_bin=arguments.get("blender") or None)
    return [{"type": "text", "text": result.summary()}]


def _content_for_result(result) -> list[dict]:
    if not result.needs_confirmation:
        return [{"type": "text", "text": result.summary()}]
    import base64

    png_path = result.outputs.get("mapping")
    if png_path is None or not Path(png_path).is_file():
        return [{"type": "text", "text": result.confirmation_text}]
    encoded = base64.standard_b64encode(Path(png_path).read_bytes()).decode("ascii")
    return [
        {"type": "text", "text": result.confirmation_text},
        {"type": "image", "data": encoded, "mimeType": "image/png"},
    ]


def _optional_float(value):
    if value is None:
        return None
    return float(value)


def _animate_schema() -> dict:
    return {
        "name": "animate_video",
        "description": (
            "Turn a video of a person into a rigged 3D character animation. "
            "Scores how well the body maps onto the target rig before Blender bakes. "
            "High confidence bakes immediately. Low confidence returns a mapping image "
            "and does not bake until bake_animation is called."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_path": {"type": "string", "description": "Path to the input video."},
                "out_dir": {
                    "type": "string",
                    "description": "Output directory. Defaults to out/animate-me.",
                },
                "max_seconds": {
                    "type": "number",
                    "description": "Use only the first N seconds. 0 means the whole file.",
                },
                "no_render": {
                    "type": "boolean",
                    "description": "Skip the preview render and still write the 3D files.",
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Auto-bake at or above this score. Default 0.80.",
                },
                "force": {
                    "type": "boolean",
                    "description": "Bake even when confidence is below the threshold.",
                },
                "confirm": {
                    "type": "boolean",
                    "description": "Same as force. Bake even when confidence is low.",
                },
                "target_rig": {
                    "type": "string",
                    "description": "Optional .json, .glb, or .gltf rig. Default is the built-in mannequin.",
                },
            },
            "required": ["video_path"],
        },
    }


def _bake_schema() -> dict:
    return {
        "name": "bake_animation",
        "description": (
            "Bake a motion that animate_video already saved. Does not track the video again. "
            "Use this after the user approves a low-confidence mapping."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "out_dir": {
                    "type": "string",
                    "description": "Directory that contains motion.json from animate_video.",
                },
                "blender": {
                    "type": "string",
                    "description": "Optional Blender executable.",
                },
            },
            "required": ["out_dir"],
        },
    }


def _tool_error(request_id, message: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {"content": [{"type": "text", "text": message}], "isError": True},
    }


def _log_dependency_status() -> None:
    from animate_me.doctor import collect_checks, failure_message

    checks = collect_checks(render=True)
    failed = [check for check in checks if check.required and not check.ok]
    if failed:
        print(failure_message(checks), file=sys.stderr, flush=True)
    else:
        print("animate-me dependencies are ready.", file=sys.stderr, flush=True)


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()
