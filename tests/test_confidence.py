import base64
import json

from animate_me.confidence import (
    DEFAULT_MIN_CONFIDENCE,
    assess_lengths,
    mannequin_lengths,
    render_mapping,
)
from animate_me.mcp_server import handle
from animate_me.pipeline import RunResult
from animate_me.rigs import load_target_rig


def test_identical_proportions_score_near_one():
    target = mannequin_lengths()
    report = assess_lengths(target, target, target_name="mannequin")
    assert report.score == 1.0
    assert report.height_ratio == 1.0
    assert report.passed
    assert report.threshold == DEFAULT_MIN_CONFIDENCE
    assert all(segment.status == "ok" for segment in report.segments)


def test_uniform_height_change_stays_confident():
    target = mannequin_lengths()
    taller = {name: length * 1.25 for name, length in target.items()}
    report = assess_lengths(taller, target)
    assert report.score > 0.98
    assert report.height_ratio == 1.25
    assert report.passed


def test_badly_mismatched_limbs_score_low():
    target = mannequin_lengths()
    source = dict(target)
    for name in ("UpperArm.L", "UpperArm.R", "ForeArm.L", "ForeArm.R"):
        source[name] = target[name] * 2.4
    for name in ("UpLeg.L", "UpLeg.R", "Leg.L", "Leg.R"):
        source[name] = target[name] * 0.45
    report = assess_lengths(source, target)
    assert report.score < 0.55
    assert report.passed is False
    assert report.worst_joint in {"UpperArm.L", "UpperArm.R", "ForeArm.L", "ForeArm.R", "UpLeg.L", "UpLeg.R", "Leg.L", "Leg.R"}
    assert any(segment.status == "stretched" for segment in report.segments)


def test_mapping_png_is_a_real_image(tmp_path):
    target = mannequin_lengths()
    source = dict(target)
    source["UpperArm.L"] = target["UpperArm.L"] * 2.2
    source["UpperArm.R"] = target["UpperArm.R"] * 2.2
    report = assess_lengths(source, target, target_name="mannequin")
    path = tmp_path / "mapping.png"
    render_mapping(report, path)
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG")
    assert len(data) > 2000


def test_low_confidence_mcp_result_has_text_and_image(tmp_path, monkeypatch):
    target = mannequin_lengths()
    source = dict(target)
    source["UpLeg.L"] = target["UpLeg.L"] * 0.4
    source["UpLeg.R"] = target["UpLeg.R"] * 0.4
    source["Leg.L"] = target["Leg.L"] * 0.4
    source["Leg.R"] = target["Leg.R"] * 0.4
    report = assess_lengths(source, target)
    png = tmp_path / "mapping.png"
    render_mapping(report, png)
    text = report.confirmation_text(tmp_path)

    def fake_run(*args, **kwargs):
        return RunResult(
            out_dir=tmp_path,
            frames=4,
            fps=30,
            detected_frames=4,
            outputs={"mapping": png, "motion": tmp_path / "motion.json"},
            needs_confirmation=True,
            confidence_line=report.one_line(),
            confirmation_text=text,
        )

    monkeypatch.setattr("animate_me.doctor.require_ready", lambda **kwargs: None)
    monkeypatch.setattr("animate_me.pipeline.run", fake_run)
    response = handle(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "animate_video",
                "arguments": {"video_path": str(tmp_path / "clip.mp4")},
            },
        }
    )
    content = response["result"]["content"]
    assert response["result"]["isError"] is False
    assert content[0]["type"] == "text"
    assert "Show the mapping image" in content[0]["text"]
    assert "bake_animation" in content[0]["text"]
    assert content[1]["type"] == "image"
    assert content[1]["mimeType"] == "image/png"
    assert base64.standard_b64decode(content[1]["data"]).startswith(b"\x89PNG")


def test_json_target_rig_overrides_a_bone(tmp_path):
    payload = {"name": "Hero", "bones": {"UpperArm.L": 0.5, "LeftArm": 0.5}}
    path = tmp_path / "hero.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    rig = load_target_rig(path)
    assert rig.name == "Hero"
    assert rig.lengths["UpperArm.L"] == 0.5
    assert rig.lengths["UpLeg.L"] == mannequin_lengths()["UpLeg.L"]
