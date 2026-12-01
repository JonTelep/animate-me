"""Score how safely a captured body can drive a target rig.

The retarget copies bone directions and keeps the target's bone lengths. A
person who is simply taller or shorter than the character still maps cleanly.
A person whose arms, legs, or torso take a very different share of their
height does not: the pose will look stretched. The score measures that
proportion gap, then lowers it when landmarks are hard to see or the bone
length jitters from frame to frame. Neck and head lengths are included in
height, but they are not scored: the 33 landmarks do not sit on the ends of
those bones.

Default threshold is 0.80. At that level the weighted proportion error is
under about 20 percent and tracking is usable, so the bake can proceed
without asking. Below it, the caller must show the mapping image and wait
for approval. Height ratio is reported and does not, by itself, reduce the
score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from animate_me.landmarks import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

DEFAULT_MIN_CONFIDENCE = 0.80

# How much each measured segment contributes to the score.
# Limbs and the torso dominate. Hands, feet, and the head are noisier.
SEGMENT_WEIGHTS: dict[str, float] = {
    "UpperArm.L": 1.0,
    "UpperArm.R": 1.0,
    "ForeArm.L": 1.0,
    "ForeArm.R": 1.0,
    "UpLeg.L": 1.0,
    "UpLeg.R": 1.0,
    "Leg.L": 1.0,
    "Leg.R": 1.0,
    "Torso": 1.0,
    "Shoulder.L": 0.45,
    "Shoulder.R": 0.45,
    "Foot.L": 0.40,
    "Foot.R": 0.40,
    "Hand.L": 0.25,
    "Hand.R": 0.25,
}

# Drawn bones that inherit a measured segment's color.
SEGMENT_BONES: dict[str, tuple[str, ...]] = {
    "Torso": ("Spine", "Chest"),
    "UpperArm.L": ("UpperArm.L",),
    "UpperArm.R": ("UpperArm.R",),
    "ForeArm.L": ("ForeArm.L",),
    "ForeArm.R": ("ForeArm.R",),
    "UpLeg.L": ("UpLeg.L",),
    "UpLeg.R": ("UpLeg.R",),
    "Leg.L": ("Leg.L",),
    "Leg.R": ("Leg.R",),
    "Shoulder.L": ("Shoulder.L",),
    "Shoulder.R": ("Shoulder.R",),
    "Foot.L": ("Foot.L",),
    "Foot.R": ("Foot.R",),
    "Neck": ("Neck",),
    "Head": ("Head",),
    "Hand.L": ("Hand.L",),
    "Hand.R": ("Hand.R",),
}

_OK_ERROR = 0.15
_STRETCH_ERROR = 0.35
_LOW_VISIBILITY = 0.45
_HIGH_JITTER = 0.18


@dataclass
class SegmentScore:
    name: str
    source_length: float
    target_length: float
    relative_error: float
    visibility: float
    jitter: float
    status: str


@dataclass
class ConfidenceReport:
    score: float
    threshold: float
    height_ratio: float
    source_height: float
    target_height: float
    worst_joint: str
    worst_error: float
    target_name: str
    segments: list[SegmentScore] = field(default_factory=list)
    source_lengths: dict[str, float] = field(default_factory=dict)
    target_lengths: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.score >= self.threshold

    def one_line(self) -> str:
        return (
            f"Mapping confidence {self.score:.2f} (threshold {self.threshold:.2f}), "
            f"height ratio {self.height_ratio:.2f}, "
            f"worst joint {self.worst_joint} ({self.worst_error:.0%} proportion error)."
        )

    def detail_lines(self) -> list[str]:
        lines = [
            self.one_line(),
            f"Target rig: {self.target_name}.",
            f"Source height {self.source_height:.2f} m, target height {self.target_height:.2f} m.",
            "Height is divided out of the score. Only limb proportions, visibility, and jitter change it.",
        ]
        flagged = [segment for segment in self.segments if segment.status != "ok"]
        flagged.sort(key=lambda segment: segment.relative_error, reverse=True)
        if not flagged:
            lines.append("No segment is stretched or uncertain.")
            return lines
        lines.append("Segments that need a look:")
        for segment in flagged:
            lines.append(
                f"- {segment.name}: source {segment.source_length:.2f} m, "
                f"target {segment.target_length:.2f} m, "
                f"proportion error {segment.relative_error:.0%}, "
                f"visibility {segment.visibility:.2f}, jitter {segment.jitter:.2f}, "
                f"{segment.status}."
            )
        return lines

    def confirmation_text(self, out_dir) -> str:
        lines = self.detail_lines()
        lines.extend(
            [
                "",
                "Blender was not started because mapping confidence is below the threshold.",
                "Show the mapping image to the user and ask whether to bake this motion onto the target.",
                "Green bones match the target proportions. Amber bones are stretched or compressed. "
                "Red bones are uncertain because tracking was weak or jittery.",
                "If the user approves, bake the saved motion without tracking the video again:",
                f"  animate-me bake {out_dir}",
                "Or call the bake_animation tool with this out_dir.",
            ]
        )
        return "\n".join(lines)


def mannequin_lengths() -> dict[str, float]:
    """Bone lengths of the built-in mannequin, plus a combined Torso segment."""
    from animate_me.skeleton import rest_bones

    lengths = {bone.name: bone.length() for bone in rest_bones()}
    lengths["Torso"] = lengths["Spine"] + lengths["Chest"]
    return lengths


def measure_source(world, visibility) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Median bone lengths, visibility, and length jitter from world landmarks.

    ``world`` is (frames, 33, 3) in MediaPipe meters. Distances do not depend
    on axis orientation. Jitter is the coefficient of variation of the length.
    """
    points = np.asarray(world, dtype=np.float64)
    seen = np.asarray(visibility, dtype=np.float64)
    if points.ndim != 3 or points.shape[1] < 33:
        raise ValueError("world landmarks must have shape (frames, 33, 3)")

    def series(start: int, end: int) -> np.ndarray:
        return np.linalg.norm(points[:, start] - points[:, end], axis=1)

    def between(start_xyz: np.ndarray, end_xyz: np.ndarray) -> np.ndarray:
        return np.linalg.norm(start_xyz - end_xyz, axis=1)

    mid_shoulder = 0.5 * (points[:, LEFT_SHOULDER] + points[:, RIGHT_SHOULDER])
    mid_hip = 0.5 * (points[:, LEFT_HIP] + points[:, RIGHT_HIP])
    mid_ear = 0.5 * (points[:, LEFT_EAR] + points[:, RIGHT_EAR])

    raw = {
        "UpperArm.L": (series(LEFT_SHOULDER, LEFT_ELBOW), 0.5 * (seen[:, LEFT_SHOULDER] + seen[:, LEFT_ELBOW])),
        "UpperArm.R": (series(RIGHT_SHOULDER, RIGHT_ELBOW), 0.5 * (seen[:, RIGHT_SHOULDER] + seen[:, RIGHT_ELBOW])),
        "ForeArm.L": (series(LEFT_ELBOW, LEFT_WRIST), 0.5 * (seen[:, LEFT_ELBOW] + seen[:, LEFT_WRIST])),
        "ForeArm.R": (series(RIGHT_ELBOW, RIGHT_WRIST), 0.5 * (seen[:, RIGHT_ELBOW] + seen[:, RIGHT_WRIST])),
        "Hand.L": (series(LEFT_WRIST, LEFT_INDEX), 0.5 * (seen[:, LEFT_WRIST] + seen[:, LEFT_INDEX])),
        "Hand.R": (series(RIGHT_WRIST, RIGHT_INDEX), 0.5 * (seen[:, RIGHT_WRIST] + seen[:, RIGHT_INDEX])),
        "UpLeg.L": (series(LEFT_HIP, LEFT_KNEE), 0.5 * (seen[:, LEFT_HIP] + seen[:, LEFT_KNEE])),
        "UpLeg.R": (series(RIGHT_HIP, RIGHT_KNEE), 0.5 * (seen[:, RIGHT_HIP] + seen[:, RIGHT_KNEE])),
        "Leg.L": (series(LEFT_KNEE, LEFT_ANKLE), 0.5 * (seen[:, LEFT_KNEE] + seen[:, LEFT_ANKLE])),
        "Leg.R": (series(RIGHT_KNEE, RIGHT_ANKLE), 0.5 * (seen[:, RIGHT_KNEE] + seen[:, RIGHT_ANKLE])),
        "Foot.L": (series(LEFT_HEEL, LEFT_FOOT_INDEX), 0.5 * (seen[:, LEFT_HEEL] + seen[:, LEFT_FOOT_INDEX])),
        "Foot.R": (series(RIGHT_HEEL, RIGHT_FOOT_INDEX), 0.5 * (seen[:, RIGHT_HEEL] + seen[:, RIGHT_FOOT_INDEX])),
        "Shoulder.L": (between(points[:, LEFT_SHOULDER], mid_shoulder), seen[:, LEFT_SHOULDER]),
        "Shoulder.R": (between(points[:, RIGHT_SHOULDER], mid_shoulder), seen[:, RIGHT_SHOULDER]),
        "Torso": (between(mid_shoulder, mid_hip), 0.5 * (seen[:, LEFT_SHOULDER] + seen[:, LEFT_HIP])),
        "Neck": (between(mid_ear, mid_shoulder), 0.5 * (seen[:, LEFT_EAR] + seen[:, LEFT_SHOULDER])),
        "Head": (between(points[:, NOSE], mid_ear), 0.5 * (seen[:, NOSE] + seen[:, LEFT_EAR])),
    }
    lengths: dict[str, float] = {}
    visibility_out: dict[str, float] = {}
    jitter: dict[str, float] = {}
    for name, (values, joint_visibility) in raw.items():
        median = float(np.median(values))
        mean = float(np.mean(values))
        lengths[name] = max(median, 1e-4)
        visibility_out[name] = float(np.clip(np.mean(joint_visibility), 0.0, 1.0))
        jitter[name] = float(np.std(values) / mean) if mean > 1e-6 else 0.0
    return lengths, visibility_out, jitter


def assess_lengths(
    source: dict[str, float],
    target: dict[str, float],
    *,
    visibility: dict[str, float] | None = None,
    jitter: dict[str, float] | None = None,
    threshold: float = DEFAULT_MIN_CONFIDENCE,
    target_name: str = "mannequin",
) -> ConfidenceReport:
    """Compare segment lengths after dividing each by its skeleton height."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    visibility = visibility or {}
    jitter = jitter or {}
    source_height = _height(source)
    target_height = _height(target)
    height_ratio = source_height / target_height if target_height > 1e-6 else 1.0

    segments: list[SegmentScore] = []
    weight_sum = 0.0
    error_sum = 0.0
    tracking_weight = 0.0
    tracking_sum = 0.0
    for name, weight in SEGMENT_WEIGHTS.items():
        if name not in source or name not in target:
            continue
        source_fraction = source[name] / source_height
        target_fraction = target[name] / target_height
        if target_fraction <= 1e-8:
            continue
        relative_error = abs(source_fraction - target_fraction) / target_fraction
        seen = float(np.clip(visibility.get(name, 1.0), 0.0, 1.0))
        shake = max(0.0, float(jitter.get(name, 0.0)))
        stability = float(np.clip(1.0 - shake / 0.20, 0.0, 1.0))
        status = _status(relative_error, seen, shake)
        segments.append(
            SegmentScore(
                name=name,
                source_length=float(source[name]),
                target_length=float(target[name]),
                relative_error=float(relative_error),
                visibility=seen,
                jitter=shake,
                status=status,
            )
        )
        weight_sum += weight
        error_sum += weight * relative_error
        tracking_weight += weight
        tracking_sum += weight * (0.5 * seen + 0.5 * stability)

    if weight_sum <= 0.0:
        raise ValueError("no overlapping segments to score")
    proportion_score = float(np.clip(1.0 - error_sum / weight_sum, 0.0, 1.0))
    tracking = tracking_sum / tracking_weight
    # Tracking can pull a perfect proportion match down to 0.75, under the
    # default 0.80 threshold, when landmarks are missing or unstable.
    score = float(np.clip(proportion_score * (0.75 + 0.25 * tracking), 0.0, 1.0))
    worst = max(segments, key=lambda segment: segment.relative_error)
    return ConfidenceReport(
        score=score,
        threshold=float(threshold),
        height_ratio=float(height_ratio),
        source_height=float(source_height),
        target_height=float(target_height),
        worst_joint=worst.name,
        worst_error=worst.relative_error,
        target_name=target_name,
        segments=segments,
        source_lengths=dict(source),
        target_lengths=dict(target),
    )


def render_mapping(report: ConfidenceReport, path) -> None:
    """Draw the source and target skeletons side by side. No Blender required."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1200, 720
    image = Image.new("RGB", (width, height), (32, 36, 42))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((32, 24), report.one_line(), fill=(236, 238, 242), font=font)
    draw.text(
        (32, 48),
        "Left: source body, lengths from the video. Right: target rig. Each figure is fit in its panel.",
        fill=(186, 194, 204),
        font=font,
    )
    colors = _bone_colors(report)
    _draw_figure(draw, report.source_lengths, (40, 160, 560, 600), colors, "Source")
    _draw_figure(draw, report.target_lengths, (640, 160, 1160, 600), colors, report.target_name)
    _legend(draw, font)
    image.save(path)


def _height(lengths: dict[str, float]) -> float:
    thigh = 0.5 * (lengths["UpLeg.L"] + lengths["UpLeg.R"])
    shin = 0.5 * (lengths["Leg.L"] + lengths["Leg.R"])
    return float(lengths["Torso"] + thigh + shin + lengths["Neck"] + lengths["Head"])


def _status(relative_error: float, visibility: float, jitter: float) -> str:
    if visibility < _LOW_VISIBILITY or jitter > _HIGH_JITTER:
        return "uncertain"
    if relative_error >= _OK_ERROR:
        return "stretched"
    return "ok"


def _bone_colors(report: ConfidenceReport) -> dict[str, tuple[int, int, int]]:
    palette = {
        "ok": (61, 186, 122),
        "stretched": (224, 161, 38),
        "uncertain": (212, 83, 78),
    }
    colors = {bone.name: (150, 158, 168) for bone in _rest()}
    by_name = {segment.name: segment.status for segment in report.segments}
    for segment_name, status in by_name.items():
        for bone_name in SEGMENT_BONES.get(segment_name, ()):
            colors[bone_name] = palette[status]
    return colors


def _rest():
    from animate_me.skeleton import rest_bones

    return rest_bones()


def _split_torso(lengths: dict[str, float]) -> dict[str, float]:
    """Turn a Torso total into Spine and Chest using the mannequin's share."""
    base = mannequin_lengths()
    out = dict(lengths)
    if "Torso" in out:
        share = base["Spine"] / base["Torso"]
        out["Spine"] = out["Torso"] * share
        out["Chest"] = out["Torso"] * (1.0 - share)
    return out


def _figure_segments(lengths: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Place each bone in the mannequin rest pose with the given lengths."""
    bones = _rest()
    by_name = {bone.name: bone for bone in bones}
    resolved = _split_torso(lengths)
    heads: dict[str, np.ndarray] = {}
    tails: dict[str, np.ndarray] = {}
    for bone in bones:
        rest_head = np.array(bone.head, dtype=np.float64)
        rest_tail = np.array(bone.tail, dtype=np.float64)
        direction = rest_tail - rest_head
        rest_length = float(np.linalg.norm(direction))
        desired = float(resolved.get(bone.name, rest_length))
        direction = direction / rest_length if rest_length > 1e-8 else np.array([0.0, 0.0, 1.0])
        if bone.parent is None:
            head = np.array([0.0, 0.0, 0.0])
        else:
            parent = by_name[bone.parent]
            parent_rest_tail = np.array(parent.tail, dtype=np.float64)
            if float(np.linalg.norm(rest_head - parent_rest_tail)) <= 0.05:
                head = tails[bone.parent]
            else:
                parent_rest_head = np.array(parent.head, dtype=np.float64)
                head = heads[bone.parent] + (rest_head - parent_rest_head)
        heads[bone.name] = head
        tails[bone.name] = head + direction * desired
    return {name: (heads[name], tails[name]) for name in heads}


def _draw_figure(draw, lengths, box, colors, label: str) -> None:
    left, top, right, bottom = box
    segments = _figure_segments(lengths)
    xs = []
    zs = []
    for head, tail in segments.values():
        xs.extend((head[0], tail[0]))
        zs.extend((head[2], tail[2]))
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    span_x = max(max_x - min_x, 1e-3)
    span_z = max(max_z - min_z, 1e-3)
    pad = 36
    scale = min((right - left - 2 * pad) / span_x, (bottom - top - 2 * pad) / span_z)
    origin_x = (left + right) / 2
    origin_y = bottom - pad

    def project(point: np.ndarray) -> tuple[float, float]:
        x = origin_x + (point[0] - (min_x + max_x) / 2) * scale
        y = origin_y - (point[2] - min_z) * scale
        return x, y

    draw.rounded_rectangle((left, top, right, bottom), radius=16, fill=(24, 28, 34))
    for name, (head, tail) in segments.items():
        color = colors.get(name, (150, 158, 168))
        start = project(head)
        end = project(tail)
        draw.line((start, end), fill=color, width=8)
        draw.ellipse((start[0] - 5, start[1] - 5, start[0] + 5, start[1] + 5), fill=color)
        draw.ellipse((end[0] - 5, end[1] - 5, end[0] + 5, end[1] + 5), fill=color)
    draw.text((left + 16, top + 12), label, fill=(236, 238, 242))


def _legend(draw, font) -> None:
    items = (
        ((61, 186, 122), "Green: proportions match"),
        ((224, 161, 38), "Amber: stretched or compressed"),
        ((212, 83, 78), "Red: uncertain tracking"),
    )
    x = 32
    for color, label in items:
        draw.rectangle((x, 670, x + 18, 688), fill=color)
        draw.text((x + 26, 672), label, fill=(236, 238, 242), font=font)
        x += 280
