import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from animate_me.doctor import Check
from animate_me.pipeline import RunResult
from animate_me.web import HOST, LocalApp, make_server, parse_multipart


def _request(base: str, path: str, data: bytes | None = None, content_type: str | None = None):
    method = "POST" if data is not None else "GET"
    request = urllib.request.Request(base + path, data=data, method=method)
    if content_type:
        request.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _serve(app: LocalApp):
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def _ok_checks():
    return [Check("Blender", True, "ok", "", True), Check("ffmpeg", True, "ok", "", True)]


def _multipart(model: str, clip: bytes) -> tuple[bytes, str]:
    boundary = "----animate-me-test"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="clip"; filename="clip.webm"\r\n'
        f"Content-Type: video/webm\r\n\r\n"
    ).encode() + clip + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def test_server_binds_localhost_and_serves_the_page(tmp_path):
    app = LocalApp(tmp_path / "models", tmp_path / "out", checks=_ok_checks)
    server, base = _serve(app)
    try:
        assert server.server_address[0] == HOST == "127.0.0.1"
        status, body = _request(base, "/")
        assert status == 200
        text = body.decode()
        assert "Record" in text
        assert "Stop recording" in text
        assert "three@0.170.0" in text
    finally:
        server.shutdown()
        server.server_close()


def test_models_include_the_mannequin_and_local_files(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "hero.json").write_text('{"name": "Hero", "bones": {"UpperArm.L": 0.3}}', encoding="utf-8")
    (models / "ignore.fbx").write_bytes(b"fbx")
    app = LocalApp(models, tmp_path / "out", checks=_ok_checks)
    server, base = _serve(app)
    try:
        status, body = _request(base, "/api/models")
        assert status == 200
        payload = json.loads(body)
        ids = [item["id"] for item in payload]
        assert ids[0] == "mannequin"
        assert "hero.json" in ids
        assert "ignore.fbx" not in ids
    finally:
        server.shutdown()
        server.server_close()


def test_upload_is_rejected_when_preflight_fails(tmp_path):
    calls = []

    def runner(*args, **kwargs):
        calls.append(args)
        raise AssertionError("pipeline should not run")

    def checks():
        return [Check("Blender", False, "not on PATH", "Install Blender 4.0 or newer.", True)]

    app = LocalApp(tmp_path / "models", tmp_path / "out", runner=runner, checks=checks)
    server, base = _serve(app)
    try:
        body, content_type = _multipart("mannequin", b"clip-bytes")
        status, raw = _request(base, "/api/jobs", body, content_type)
        assert status == 409
        payload = json.loads(raw)
        assert "Install Blender" in payload["preflight"]["checks"][0]["fix"]
        assert calls == []
    finally:
        server.shutdown()
        server.server_close()


def test_low_confidence_then_bake_uses_saved_motion(tmp_path):
    tracked = []
    baked = []

    def runner(video, out_dir, target_rig):
        tracked.append((Path(video).name, target_rig))
        out = Path(out_dir)
        mapping = out / "mapping.png"
        mapping.write_bytes(b"\x89PNG\r\n\x1a\nlow")
        (out / "motion.json").write_text("{}", encoding="utf-8")
        return RunResult(
            out_dir=out,
            frames=3,
            fps=30,
            detected_frames=3,
            outputs={"mapping": mapping},
            needs_confirmation=True,
            confirmation_text="Show the mapping image to the user and ask.",
        )

    def baker(out_dir):
        baked.append(Path(out_dir))
        out = Path(out_dir)
        for name in ("animate_me.glb", "animate_me.fbx", "animate_me.blend", "animate_me.bvh"):
            (out / name).write_bytes(b"file")
        return RunResult(
            out_dir=out,
            frames=3,
            fps=30,
            detected_frames=3,
            outputs={"glb": out / "animate_me.glb"},
            confidence_line="Baked the saved motion without tracking the video again.",
        )

    models = tmp_path / "models"
    models.mkdir()
    (models / "hero.json").write_text("{}", encoding="utf-8")
    app = LocalApp(models, tmp_path / "out", runner=runner, baker=baker, checks=_ok_checks)
    server, base = _serve(app)
    try:
        body, content_type = _multipart("hero.json", b"webm-bytes")
        status, raw = _request(base, "/api/jobs", body, content_type)
        assert status == 202
        job_id = json.loads(raw)["id"]
        job = _wait(base, job_id)
        assert job["state"] == "needs_confirmation"
        assert "Show the mapping image" in job["message"]
        assert tracked == [("input.webm", str((models / "hero.json").resolve()))]
        map_status, map_body = _request(base, f"/api/jobs/{job_id}/mapping.png")
        assert map_status == 200
        assert map_body.startswith(b"\x89PNG")
        status, _ = _request(base, f"/api/jobs/{job_id}/bake", b"")
        assert status == 202
        done = _wait(base, job_id)
        assert done["state"] == "done"
        assert len(baked) == 1
        assert len(tracked) == 1
        file_status, file_body = _request(base, f"/api/jobs/{job_id}/files/animate_me.glb")
        assert file_status == 200
        assert file_body == b"file"
        missing, _ = _request(base, f"/api/jobs/{job_id}/files/../secret")
        assert missing == 404
    finally:
        server.shutdown()
        server.server_close()


def test_parse_multipart_keeps_binary_clip():
    body, content_type = _multipart("mannequin", b"\x00\x01\xffclip")
    fields = parse_multipart(body, content_type)
    assert fields["model"]["data"] == b"mannequin"
    assert fields["clip"]["filename"] == "clip.webm"
    assert fields["clip"]["data"] == b"\x00\x01\xffclip"


def _wait(base: str, job_id: str) -> dict:
    import time

    last = {}
    for _ in range(50):
        status, raw = _request(base, f"/api/jobs/{job_id}")
        assert status == 200
        last = json.loads(raw)
        if last["state"] != "running":
            return last
        time.sleep(0.02)
    raise AssertionError(f"job stayed running: {last}")
