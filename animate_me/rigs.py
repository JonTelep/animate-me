"""Target rigs for the confidence check.

The built-in mannequin is the default. A user rig can be a JSON bone table
or a glTF file (.glb or .gltf) whose joint names match the mannequin, or a
short list of aliases (Mixamo-style LeftArm, and so on). FBX is named in the
API so callers can pass one, but reading FBX needs Blender and is not done
in this step. Unmatched bones keep the mannequin length, so a partial table
only changes the joints it lists.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from animate_me import AnimateError
from animate_me.confidence import mannequin_lengths

_ALIASES = {
    "upperarml": "UpperArm.L",
    "leftupperarm": "UpperArm.L",
    "leftarm": "UpperArm.L",
    "upperarmr": "UpperArm.R",
    "rightupperarm": "UpperArm.R",
    "rightarm": "UpperArm.R",
    "forearml": "ForeArm.L",
    "leftforearm": "ForeArm.L",
    "lowerarml": "ForeArm.L",
    "forearmr": "ForeArm.R",
    "rightforearm": "ForeArm.R",
    "lowerarmr": "ForeArm.R",
    "handl": "Hand.L",
    "lefthand": "Hand.L",
    "handr": "Hand.R",
    "righthand": "Hand.R",
    "uplegl": "UpLeg.L",
    "leftupleg": "UpLeg.L",
    "thighl": "UpLeg.L",
    "leftthigh": "UpLeg.L",
    "uplegr": "UpLeg.R",
    "rightupleg": "UpLeg.R",
    "thighr": "UpLeg.R",
    "rightthigh": "UpLeg.R",
    "legl": "Leg.L",
    "leftleg": "Leg.L",
    "calfl": "Leg.L",
    "leftcalf": "Leg.L",
    "legr": "Leg.R",
    "rightleg": "Leg.R",
    "calfr": "Leg.R",
    "rightcalf": "Leg.R",
    "footl": "Foot.L",
    "leftfoot": "Foot.L",
    "footr": "Foot.R",
    "rightfoot": "Foot.R",
    "shoulderl": "Shoulder.L",
    "leftshoulder": "Shoulder.L",
    "claviclel": "Shoulder.L",
    "shoulderr": "Shoulder.R",
    "rightshoulder": "Shoulder.R",
    "clavicler": "Shoulder.R",
    "spine": "Spine",
    "spine1": "Chest",
    "spine2": "Chest",
    "chest": "Chest",
    "neck": "Neck",
    "head": "Head",
    "torso": "Torso",
}


@dataclass(frozen=True)
class TargetRig:
    name: str
    lengths: dict[str, float]
    source: str


def mannequin_rig() -> TargetRig:
    return TargetRig(name="mannequin", lengths=mannequin_lengths(), source="built-in")


def load_target_rig(path) -> TargetRig:
    """Load bone lengths from JSON or glTF. FBX is rejected with a fix."""
    file_path = Path(path)
    if not file_path.is_file():
        raise AnimateError(f"Target rig not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        parsed, name = _load_json(file_path)
    elif suffix in {".glb", ".gltf"}:
        parsed, name = _load_gltf(file_path)
    elif suffix == ".fbx":
        raise AnimateError(
            "FBX rigs are not read during the confidence check. "
            "Export a glTF (.glb) or a JSON bone table "
            '{"name": "Hero", "bones": {"UpperArm.L": 0.28, "UpLeg.L": 0.42}}.'
        )
    else:
        raise AnimateError(
            f"Unsupported target rig type '{suffix}'. Use .json, .glb, or .gltf."
        )
    if not parsed:
        raise AnimateError(
            f"No recognizable bones in {file_path.name}. "
            "Name joints like UpperArm.L, or use Mixamo names such as LeftArm."
        )
    lengths = mannequin_lengths()
    lengths.update(parsed)
    if "Spine" in parsed or "Chest" in parsed:
        lengths["Torso"] = lengths["Spine"] + lengths["Chest"]
    return TargetRig(name=name, lengths=lengths, source=str(file_path))


def canonical_bone_name(raw: str) -> str | None:
    compact = re.sub(r"[^a-z0-9]", "", raw.lower())
    if not compact:
        return None
    if compact in _ALIASES:
        return _ALIASES[compact]
    # Already a mannequin name with the dot removed: upperarml is above.
    direct = {re.sub(r"[^a-z0-9]", "", name.lower()): name for name in mannequin_lengths()}
    return direct.get(compact)


def _load_json(path: Path) -> tuple[dict[str, float], str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnimateError(f"Target rig JSON could not be parsed: {path}") from exc
    bones = payload.get("bones", payload)
    if not isinstance(bones, dict):
        raise AnimateError("Target rig JSON needs a bones object of name to length in meters.")
    parsed: dict[str, float] = {}
    for raw_name, value in bones.items():
        if raw_name in {"name", "bones"}:
            continue
        mapped = canonical_bone_name(str(raw_name))
        if mapped is None:
            continue
        try:
            length = float(value)
        except (TypeError, ValueError) as exc:
            raise AnimateError(f"Bone length for {raw_name} is not a number.") from exc
        if length <= 0:
            raise AnimateError(f"Bone length for {raw_name} must be positive.")
        parsed[mapped] = length
    name = str(payload.get("name") or path.stem)
    return parsed, name


def _load_gltf(path: Path) -> tuple[dict[str, float], str]:
    document = _gltf_document(path)
    nodes = document.get("nodes") or []
    parsed: dict[str, float] = {}
    for node in nodes:
        raw_name = str(node.get("name") or "")
        mapped = canonical_bone_name(raw_name)
        if mapped is None:
            continue
        translation = node.get("translation")
        if not translation or len(translation) < 3:
            continue
        length = float(np_norm(translation[:3]))
        if length <= 1e-4:
            continue
        parsed[mapped] = length
    scene_name = path.stem
    if document.get("scenes"):
        scene_name = str(document["scenes"][0].get("name") or scene_name)
    return parsed, scene_name


def _gltf_document(path: Path) -> dict:
    if path.suffix.lower() == ".gltf":
        return json.loads(path.read_text(encoding="utf-8"))
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise AnimateError(f"{path.name} is not a glTF binary.")
    chunk_length, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:
        raise AnimateError(f"{path.name} does not start with a JSON chunk.")
    return json.loads(data[20 : 20 + chunk_length])


def np_norm(values) -> float:
    return float(sum(float(value) * float(value) for value in values) ** 0.5)
