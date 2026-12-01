"""Local-only web UI for animate-me.

Listens on 127.0.0.1. Recordings and outputs stay under the chosen out directory.
The page reuses the same preflight and pipeline as the MCP tools.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from animate_me.doctor import collect_checks

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_UPLOAD = 80 * 1024 * 1024
_JOB_ID = re.compile(r"^[a-f0-9]{32}$")
_FILE_NAMES = {
    "animate_me.glb",
    "animate_me.fbx",
    "animate_me.blend",
    "animate_me.bvh",
    "capture.bvh",
    "mapping.png",
    "preview.mp4",
    "preview.gif",
    "still.png",
    "confidence.json",
    "motion.json",
}
_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


class LocalApp:
    def __init__(self, models_dir, out_dir, runner=None, baker=None, checks=None):
        self.models_dir = Path(models_dir)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.runner = runner or _default_runner
        self.baker = baker or _default_baker
        self.checks = checks or (lambda: collect_checks(render=True))
        self.jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def preflight(self) -> dict:
        checks = self.checks()
        failed = [check for check in checks if check.required and not check.ok]
        return {
            "ok": not failed,
            "checks": [
                {
                    "name": check.name,
                    "ok": check.ok,
                    "detail": check.detail,
                    "fix": check.fix,
                    "required": check.required,
                }
                for check in checks
            ],
        }

    def models(self) -> list[dict]:
        found = [{"id": "mannequin", "name": "Built-in mannequin", "format": "built-in"}]
        if self.models_dir.is_dir():
            for path in sorted(self.models_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in {".json", ".glb", ".gltf"}:
                    continue
                found.append({"id": path.name, "name": path.stem, "format": path.suffix.lower().lstrip(".")})
        return found

    def resolve_model(self, model_id: str) -> str | None:
        if not model_id or model_id == "mannequin":
            return None
        if "/" in model_id or "\\" in model_id or model_id.startswith("."):
            raise ValueError("Unknown model.")
        root = self.models_dir.resolve()
        path = (self.models_dir / model_id).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError("Unknown model.") from exc
        if not path.is_file():
            raise ValueError("Unknown model.")
        if path.suffix.lower() not in {".json", ".glb", ".gltf"}:
            raise ValueError("That model format is not supported. Use JSON or glTF.")
        return str(path)

    def start_job(self, clip: bytes, filename: str, model_id: str) -> dict:
        report = self.preflight()
        if not report["ok"]:
            raise PreflightRejected(report)
        if not clip:
            raise ValueError("The recording was empty.")
        if len(clip) > MAX_UPLOAD:
            raise ValueError("The recording is larger than 80 MB.")
        target = self.resolve_model(model_id)
        job_id = uuid.uuid4().hex
        job_dir = self.out_dir / job_id
        job_dir.mkdir(parents=True)
        suffix = Path(filename or "clip.webm").suffix.lower()
        if suffix not in {".webm", ".mp4", ".mov", ".mkv"}:
            suffix = ".webm"
        video_path = job_dir / f"input{suffix}"
        video_path.write_bytes(clip)
        job = {
            "id": job_id,
            "state": "running",
            "message": "Tracking the pose and scoring the rig.",
            "dir": str(job_dir),
            "files": [],
        }
        with self._lock:
            self.jobs[job_id] = job
        thread = threading.Thread(target=self._run_job, args=(job_id, video_path, target), daemon=True)
        thread.start()
        return self.public_job(job)

    def _run_job(self, job_id: str, video_path: Path, target: str | None) -> None:
        try:
            prepared = _prepare_clip(video_path)
            result = self.runner(prepared, video_path.parent, target)
            self._store_result(job_id, result)
        except Exception as exc:  # noqa: BLE001 - show the pipeline error in the page
            self._update(job_id, state="error", message=str(exc))

    def _store_result(self, job_id: str, result) -> None:
        files = _existing_files(Path(self.jobs[job_id]["dir"]))
        if getattr(result, "needs_confirmation", False):
            self._update(
                job_id,
                state="needs_confirmation",
                message=result.confirmation_text,
                files=files,
            )
            return
        self._update(job_id, state="done", message=result.summary(), files=files)

    def bake(self, job_id: str) -> dict:
        job = self._require(job_id)
        if job["state"] != "needs_confirmation":
            raise ValueError("This job is not waiting for approval.")
        report = self.preflight()
        if not report["ok"]:
            raise PreflightRejected(report)
        self._update(job_id, state="running", message="Baking the saved motion.")
        thread = threading.Thread(target=self._bake_job, args=(job_id,), daemon=True)
        thread.start()
        return self.public_job(self.jobs[job_id])

    def _bake_job(self, job_id: str) -> None:
        try:
            result = self.baker(Path(self.jobs[job_id]["dir"]))
            files = _existing_files(Path(self.jobs[job_id]["dir"]))
            self._update(job_id, state="done", message=result.summary(), files=files)
        except Exception as exc:  # noqa: BLE001
            self._update(job_id, state="error", message=str(exc))

    def cancel(self, job_id: str) -> dict:
        job = self._require(job_id)
        if job["state"] == "done":
            return self.public_job(job)
        self._update(job_id, state="cancelled", message="Cancelled. The saved motion was not baked.")
        return self.public_job(self.jobs[job_id])

    def file_path(self, job_id: str, name: str) -> Path:
        self._require(job_id)
        if name not in _FILE_NAMES:
            raise ValueError("Unknown file.")
        path = Path(self.jobs[job_id]["dir"]) / name
        if not path.is_file():
            raise FileNotFoundError(name)
        return path

    def public_job(self, job: dict) -> dict:
        return {
            "id": job["id"],
            "state": job["state"],
            "message": job["message"],
            "files": list(job.get("files") or []),
        }

    def _require(self, job_id: str) -> dict:
        if not _JOB_ID.match(job_id or ""):
            raise KeyError(job_id)
        with self._lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _update(self, job_id: str, **fields) -> None:
        with self._lock:
            self.jobs[job_id].update(fields)


class PreflightRejected(Exception):
    def __init__(self, report: dict):
        super().__init__("Missing dependencies.")
        self.report = report


def make_server(app: LocalApp, port: int = 0) -> ThreadingHTTPServer:
    handler = _handler_factory(app)
    server = ThreadingHTTPServer((HOST, port), handler)
    return server


def serve(port: int = DEFAULT_PORT, models_dir="models", out_dir="out/web") -> None:
    app = LocalApp(models_dir, out_dir)
    server = make_server(app, port)
    host, bound = server.server_address
    print(f"animate-me local UI: http://{host}:{bound}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        server.server_close()


def parse_multipart(body: bytes, content_type: str) -> dict[str, dict]:
    match = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type, re.IGNORECASE)
    if not match:
        raise ValueError("Upload is missing a multipart boundary.")
    boundary = (match.group(1) or match.group(2)).strip().encode("utf-8")
    parts = body.split(b"--" + boundary)
    fields: dict[str, dict] = {}
    for part in parts:
        if not part or part in {b"--", b"--\r\n"}:
            continue
        chunk = part
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        if chunk.endswith(b"--"):
            chunk = chunk[:-2]
            if chunk.endswith(b"\r\n"):
                chunk = chunk[:-2]
        if b"\r\n\r\n" not in chunk:
            continue
        header_blob, data = chunk.split(b"\r\n\r\n", 1)
        headers = header_blob.decode("utf-8", "replace")
        disposition = ""
        mime = "application/octet-stream"
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disposition = line.split(":", 1)[1].strip()
            elif line.lower().startswith("content-type:"):
                mime = line.split(":", 1)[1].strip()
        name_match = re.search(r'name="([^"]+)"', disposition)
        if not name_match:
            continue
        file_match = re.search(r'filename="([^"]*)"', disposition)
        fields[name_match.group(1)] = {
            "filename": file_match.group(1) if file_match else None,
            "data": data,
            "type": mime,
        }
    return fields


def _prepare_clip(path: Path) -> Path:
    if path.suffix.lower() == ".mp4":
        return path
    from animate_me.binaries import find_ffmpeg
    import subprocess

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return path
    target = path.with_suffix(".mp4")
    completed = subprocess.run(
        [ffmpeg, "-y", "-i", str(path), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(target)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not target.is_file():
        return path
    return target


def _existing_files(directory: Path) -> list[str]:
    return sorted(name for name in _FILE_NAMES if (directory / name).is_file())


def _default_runner(video_path, out_dir, target_rig):
    from animate_me.pipeline import run

    return run(video_path, out_dir, target_rig=target_rig, render_mode="animation")


def _default_baker(out_dir):
    from animate_me.pipeline import bake

    return bake(out_dir)


def _handler_factory(app: LocalApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(fmt % args, flush=True)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._bytes(200, "text/html; charset=utf-8", _PAGE.read_bytes())
                return
            if path == "/api/preflight":
                self._json(200, app.preflight())
                return
            if path == "/api/models":
                self._json(200, app.models())
                return
            job_match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})", path)
            if job_match:
                try:
                    job = app._require(job_match.group(1))
                except KeyError:
                    self._json(404, {"message": "Unknown job."})
                    return
                self._json(200, app.public_job(job))
                return
            mapping = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/mapping.png", path)
            if mapping:
                self._send_file(mapping.group(1), "mapping.png")
                return
            download = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/files/([^/]+)", path)
            if download:
                self._send_file(download.group(1), download.group(2))
                return
            self._json(404, {"message": "Not found."})

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD:
                self._json(413, {"message": "The recording is larger than 80 MB."})
                return
            body = self.rfile.read(length) if length else b""
            if path == "/api/jobs":
                self._create_job(body)
                return
            bake_match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/bake", path)
            if bake_match:
                self._act(bake_match.group(1), app.bake)
                return
            cancel_match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/cancel", path)
            if cancel_match:
                self._act(cancel_match.group(1), app.cancel)
                return
            self._json(404, {"message": "Not found."})

        def _create_job(self, body: bytes):
            try:
                fields = parse_multipart(body, self.headers.get("Content-Type", ""))
                clip = fields.get("clip")
                if clip is None:
                    raise ValueError("Missing clip upload.")
                model = fields.get("model", {}).get("data", b"mannequin").decode("utf-8", "replace").strip()
                job = app.start_job(clip["data"], clip.get("filename") or "clip.webm", model or "mannequin")
            except PreflightRejected as exc:
                self._json(409, {"message": "Missing dependencies.", "preflight": exc.report})
                return
            except ValueError as exc:
                self._json(400, {"message": str(exc)})
                return
            self._json(202, job)

        def _act(self, job_id: str, method):
            try:
                job = method(job_id)
            except PreflightRejected as exc:
                self._json(409, {"message": "Missing dependencies.", "preflight": exc.report})
                return
            except KeyError:
                self._json(404, {"message": "Unknown job."})
                return
            except ValueError as exc:
                self._json(409, {"message": str(exc)})
                return
            self._json(202, job)

        def _send_file(self, job_id: str, name: str):
            try:
                path = app.file_path(job_id, name)
            except KeyError:
                self._json(404, {"message": "Unknown job."})
                return
            except (ValueError, FileNotFoundError):
                self._json(404, {"message": "File is not available."})
                return
            mime = "application/octet-stream"
            if name.endswith(".png"):
                mime = "image/png"
            elif name.endswith(".json"):
                mime = "application/json"
            elif name.endswith(".glb"):
                mime = "model/gltf-binary"
            self._bytes(200, mime, path.read_bytes(), download=name)

        def _json(self, status: int, payload) -> None:
            data = json.dumps(payload).encode("utf-8")
            self._bytes(status, "application/json", data)

        def _bytes(self, status: int, content_type: str, data: bytes, download: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main() -> None:
    port = int(os.environ.get("ANIMATE_ME_PORT", DEFAULT_PORT))
    models = os.environ.get("ANIMATE_ME_MODELS", "models")
    out = os.environ.get("ANIMATE_ME_OUT", "out/web")
    serve(port=port, models_dir=models, out_dir=out)


if __name__ == "__main__":
    main()
