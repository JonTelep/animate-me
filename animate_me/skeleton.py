"""Rest pose of the generated mannequin.

Space is Blender's: Z is up, the character faces -Y, and +X is the character's
left. Bone local +Y runs from head to tail. The z hint is the preferred local
+Z (facing for the torso and arms, backward for the knees, up for the feet).

The mesh is built by code in the Blender script. There is no imported body
scan and no proprietary rig.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from animate_me.math3d import frame_from_y_z

FACING = (0.0, -1.0, 0.0)
BACK = (0.0, 1.0, 0.0)
UP = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class RestBone:
    name: str
    parent: str | None
    head: tuple[float, float, float]
    tail: tuple[float, float, float]
    z_hint: tuple[float, float, float]
    radius: float
    shape: str

    def length(self) -> float:
        return float(np.linalg.norm(np.array(self.tail) - np.array(self.head)))

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "parent": self.parent,
            "head": [float(v) for v in self.head],
            "tail": [float(v) for v in self.tail],
            "z_hint": [float(v) for v in self.z_hint],
            "radius": float(self.radius),
            "shape": self.shape,
        }


def rest_bones() -> list[RestBone]:
    """Parent joints are listed before their children."""
    facing = FACING
    bones: list[RestBone] = []

    def add(name, parent, head, tail, radius, shape, z_hint=facing):
        bones.append(
            RestBone(
                name=name,
                parent=parent,
                head=tuple(head),
                tail=tuple(tail),
                z_hint=tuple(z_hint),
                radius=radius,
                shape=shape,
            )
        )

    add("Hips", None, (0.0, 0.0, 0.92), (0.0, 0.0, 1.02), 0.12, "pelvis")
    add("Spine", "Hips", (0.0, 0.0, 1.02), (0.0, 0.0, 1.20), 0.11, "spine")
    add("Chest", "Spine", (0.0, 0.0, 1.20), (0.0, 0.0, 1.40), 0.15, "chest")
    add("Neck", "Chest", (0.0, 0.0, 1.40), (0.0, 0.0, 1.52), 0.045, "neck")
    add("Head", "Neck", (0.0, 0.0, 1.52), (0.0, 0.0, 1.72), 0.115, "head")

    add("Shoulder.L", "Chest", (0.04, 0.0, 1.40), (0.20, 0.0, 1.40), 0.045, "clavicle")
    add("UpperArm.L", "Shoulder.L", (0.20, 0.0, 1.40), (0.48, 0.0, 1.40), 0.048, "limb")
    add("ForeArm.L", "UpperArm.L", (0.48, 0.0, 1.40), (0.73, 0.0, 1.40), 0.038, "limb")
    add("Hand.L", "ForeArm.L", (0.73, 0.0, 1.40), (0.84, 0.0, 1.40), 0.042, "hand")

    add("Shoulder.R", "Chest", (-0.04, 0.0, 1.40), (-0.20, 0.0, 1.40), 0.045, "clavicle")
    add("UpperArm.R", "Shoulder.R", (-0.20, 0.0, 1.40), (-0.48, 0.0, 1.40), 0.048, "limb")
    add("ForeArm.R", "UpperArm.R", (-0.48, 0.0, 1.40), (-0.73, 0.0, 1.40), 0.038, "limb")
    add("Hand.R", "ForeArm.R", (-0.73, 0.0, 1.40), (-0.84, 0.0, 1.40), 0.042, "hand")

    add("UpLeg.L", "Hips", (0.11, 0.0, 0.92), (0.11, 0.0, 0.50), 0.072, "limb", BACK)
    add("Leg.L", "UpLeg.L", (0.11, 0.0, 0.50), (0.11, 0.0, 0.08), 0.052, "limb", BACK)
    add("Foot.L", "Leg.L", (0.11, 0.0, 0.08), (0.11, -0.16, 0.035), 0.04, "foot", UP)
    add("Toe.L", "Foot.L", (0.11, -0.16, 0.035), (0.11, -0.24, 0.028), 0.032, "foot", UP)

    add("UpLeg.R", "Hips", (-0.11, 0.0, 0.92), (-0.11, 0.0, 0.50), 0.072, "limb", BACK)
    add("Leg.R", "UpLeg.R", (-0.11, 0.0, 0.50), (-0.11, 0.0, 0.08), 0.052, "limb", BACK)
    add("Foot.R", "Leg.R", (-0.11, 0.0, 0.08), (-0.11, -0.16, 0.035), 0.04, "foot", UP)
    add("Toe.R", "Foot.R", (-0.11, -0.16, 0.035), (-0.11, -0.24, 0.028), 0.032, "foot", UP)
    return bones


def rest_frames(bones: list[RestBone] | None = None) -> dict[str, np.ndarray]:
    frames: dict[str, np.ndarray] = {}
    for bone in bones if bones is not None else rest_bones():
        direction = np.array(bone.tail, dtype=np.float64) - np.array(bone.head, dtype=np.float64)
        frames[bone.name] = frame_from_y_z(direction, np.array(bone.z_hint, dtype=np.float64))
    return frames


def children_map(bones: list[RestBone]) -> dict[str | None, list[str]]:
    mapping: dict[str | None, list[str]] = {None: []}
    for bone in bones:
        mapping.setdefault(bone.name, [])
        mapping.setdefault(bone.parent, []).append(bone.name)
    return mapping
