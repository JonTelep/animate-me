"""Write and read a Z-up BVH of the captured skeleton.

The file uses meters and intrinsic XYZ Euler angles in degrees
(R = Rz @ Ry @ Rx). The root position channels are the absolute world
position of the hips joint. Child offsets are expressed in the parent rest
frame. Joint rotations are the full parent-local orientation of that joint's
frame, not a delta stored relative to a hidden bind pose.

``animate_me.bvh`` from Blender is a second file, written by Blender's own
exporter after the mannequin is posed. Use that one when a Blender-native
round trip matters. ``capture.bvh`` is this writer, and it does not need
Blender.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from animate_me.math3d import euler_xyz_matrix, matrix_to_euler_xyz, unwrap_euler
from animate_me.skeleton import RestBone, children_map, rest_frames


@dataclass
class BvhJoint:
    name: str
    offset: np.ndarray
    channels: list[str]
    children: list[str] = field(default_factory=list)
    end_offset: np.ndarray | None = None


def write_bvh(path, bones: list[RestBone], pose_frames: list[dict[str, np.ndarray]], roots, fps: float) -> None:
    path = Path(path)
    if len(pose_frames) != len(roots):
        raise ValueError("pose_frames and roots must have the same length")
    if not bones:
        raise ValueError("bones must not be empty")
    rest = rest_frames(bones)
    by_name = {bone.name: bone for bone in bones}
    kids = children_map(bones)
    root_name = kids[None][0]
    offsets = _offsets(bones, rest, by_name)
    ends = _end_sites(bones, rest, kids)

    lines = ["HIERARCHY"]
    _write_joint(lines, root_name, 0, by_name, kids, offsets, ends, is_root=True)
    lines.append("MOTION")
    lines.append(f"Frames: {len(pose_frames)}")
    frame_time = 1.0 / float(fps) if fps else 1.0 / 30.0
    lines.append(f"Frame Time: {frame_time:.6f}")

    order = _preorder(root_name, kids)
    previous: dict[str, tuple[float, float, float]] = {}
    for poses, root_delta in zip(pose_frames, roots):
        local = _local_rotations(root_name, poses, kids)
        values: list[float] = []
        absolute_root = np.array(by_name[root_name].head, dtype=np.float64) + np.asarray(root_delta, dtype=np.float64)
        for name in order:
            euler = unwrap_euler(matrix_to_euler_xyz(local[name]), previous.get(name))
            previous[name] = euler
            degrees = tuple(math.degrees(angle) for angle in euler)
            if name == root_name:
                values.extend(float(v) for v in absolute_root)
            values.extend(degrees)
        lines.append(" ".join(f"{value:.6f}" for value in values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _offsets(bones, rest, by_name) -> dict[str, np.ndarray]:
    offsets: dict[str, np.ndarray] = {}
    for bone in bones:
        if bone.parent is None:
            offsets[bone.name] = np.array(bone.head, dtype=np.float64)
            continue
        parent = by_name[bone.parent]
        delta = np.array(bone.head, dtype=np.float64) - np.array(parent.head, dtype=np.float64)
        offsets[bone.name] = rest[bone.parent].T @ delta
    return offsets


def _end_sites(bones, rest, kids) -> dict[str, np.ndarray]:
    ends: dict[str, np.ndarray] = {}
    for bone in bones:
        if kids.get(bone.name):
            continue
        delta = np.array(bone.tail, dtype=np.float64) - np.array(bone.head, dtype=np.float64)
        ends[bone.name] = rest[bone.name].T @ delta
    return ends


def _write_joint(lines, name, indent, by_name, kids, offsets, ends, is_root: bool) -> None:
    pad = "\t" * indent
    label = "ROOT" if is_root else "JOINT"
    lines.append(f"{pad}{label} {name}")
    lines.append(f"{pad}{{")
    offset = offsets[name]
    lines.append(f"{pad}\tOFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}")
    if is_root:
        lines.append(f"{pad}\tCHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation")
    else:
        lines.append(f"{pad}\tCHANNELS 3 Xrotation Yrotation Zrotation")
    for child in kids.get(name, []):
        _write_joint(lines, child, indent + 1, by_name, kids, offsets, ends, is_root=False)
    if name in ends:
        end = ends[name]
        lines.append(f"{pad}\tEnd Site")
        lines.append(f"{pad}\t{{")
        lines.append(f"{pad}\t\tOFFSET {end[0]:.6f} {end[1]:.6f} {end[2]:.6f}")
        lines.append(f"{pad}\t}}")
    lines.append(f"{pad}}}")


def _local_rotations(root_name, poses, kids) -> dict[str, np.ndarray]:
    local: dict[str, np.ndarray] = {}

    def walk(name: str, parent: str | None) -> None:
        world = poses[name]
        if parent is None:
            local[name] = world
        else:
            local[name] = poses[parent].T @ world
        for child in kids.get(name, []):
            walk(child, name)

    walk(root_name, None)
    return local


def _preorder(root_name: str, kids) -> list[str]:
    order: list[str] = []

    def walk(name: str) -> None:
        order.append(name)
        for child in kids.get(name, []):
            walk(child)

    walk(root_name)
    return order


def parse_bvh(text: str) -> tuple[dict[str, BvhJoint], str, np.ndarray, float]:
    """Parse a BVH written by :func:`write_bvh`.

    Returns joints, root name, a motion array of shape (frames, channels),
    and the frame time in seconds.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "HIERARCHY":
        raise ValueError("BVH is missing a HIERARCHY section")
    joints: dict[str, BvhJoint] = {}
    stack: list[str | None] = []
    root_name = ""
    index = 1
    while index < len(lines) and lines[index] != "MOTION":
        parts = lines[index].split()
        if parts[0] in {"ROOT", "JOINT"}:
            name = parts[1]
            parent = stack[-1] if stack else None
            index += 1
            if lines[index] != "{":
                raise ValueError(f"Expected block for {name}")
            index += 1
            offset = np.array([float(v) for v in lines[index].split()[1:4]], dtype=np.float64)
            index += 1
            channel_parts = lines[index].split()
            count = int(channel_parts[1])
            channels = channel_parts[2 : 2 + count]
            index += 1
            joint = BvhJoint(name=name, offset=offset, channels=channels)
            joints[name] = joint
            if parent is None:
                root_name = name
            else:
                joints[parent].children.append(name)
            stack.append(name)
            continue
        if parts[0] == "End":
            index += 1  # {
            index += 1
            end = np.array([float(v) for v in lines[index].split()[1:4]], dtype=np.float64)
            joints[stack[-1]].end_offset = end
            index += 1  # offset line consumed, next should be }
            index += 1
            continue
        if parts[0] == "}":
            stack.pop()
            index += 1
            continue
        if parts[0] == "{":
            index += 1
            continue
        raise ValueError(f"Unexpected BVH line: {lines[index]}")
    if lines[index] != "MOTION":
        raise ValueError("BVH is missing a MOTION section")
    frame_count = int(lines[index + 1].split(":")[1])
    frame_time = float(lines[index + 2].split(":")[1])
    rows = []
    for line in lines[index + 3 :]:
        rows.append([float(value) for value in line.split()])
    if len(rows) != frame_count:
        raise ValueError(f"BVH declared {frame_count} frames but has {len(rows)}")
    motion = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 0))
    return joints, root_name, motion, frame_time


def reconstruct(joints: dict[str, BvhJoint], root_name: str, motion_row: np.ndarray):
    """Return world rotations and positions for one motion row."""
    order = _preorder(root_name, {name: joint.children for name, joint in joints.items()})
    cursor = 0
    local_rot: dict[str, np.ndarray] = {}
    root_position = None
    for name in order:
        joint = joints[name]
        if "Xposition" in joint.channels:
            root_position = motion_row[cursor : cursor + 3].astype(np.float64)
            cursor += 3
        angles = motion_row[cursor : cursor + 3].astype(np.float64)
        cursor += 3
        radians = tuple(math.radians(float(angle)) for angle in angles)
        local_rot[name] = euler_xyz_matrix(*radians)
    if root_position is None:
        raise ValueError("BVH root has no position channels")

    world_rot: dict[str, np.ndarray] = {}
    world_pos: dict[str, np.ndarray] = {}

    def walk(name: str, parent: str | None) -> None:
        if parent is None:
            world_rot[name] = local_rot[name]
            world_pos[name] = root_position
            return
        world_rot[name] = world_rot[parent] @ local_rot[name]
        world_pos[name] = world_pos[parent] + world_rot[parent] @ joints[name].offset

    def walk_all(name: str, parent: str | None) -> None:
        walk(name, parent)
        for child in joints[name].children:
            walk_all(child, name)

    walk_all(root_name, None)
    return world_rot, world_pos
