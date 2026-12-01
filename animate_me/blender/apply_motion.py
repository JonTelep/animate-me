"""Build the mannequin, apply a motion file, export, and render.

Run inside Blender, not with the system Python:

    blender --background --python apply_motion.py -- motion.json out/

The character is generated here. Nothing in this file loads an external mesh.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

CAM_OFFSET = Vector((0.85, -2.70, 0.22))
LOOK_OFFSET = Vector((0.0, 0.0, 0.18))
LENS_MM = 36.0


def main() -> None:
    motion_path, out_dir = _args()
    data = json.loads(Path(motion_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _prepare_scene(scene, data)
    body, feet, eyes = _materials()
    armature = _build_armature(data["rest"])
    _build_meshes(armature, data["rest"], body, feet, eyes)
    _build_world(scene)
    camera = _build_camera(scene)
    _build_lights(scene)
    _animate(scene, armature, camera, data)
    _linearize_actions()
    scene.frame_set(1)
    blend_path = out / "animate_me.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"EXPORT blend {blend_path}", flush=True)
    _export_glb(out / "animate_me.glb", armature)
    _export_fbx(out / "animate_me.fbx", armature)
    _export_bvh(out / "animate_me.bvh", armature, len(data["frames"]))
    render = data.get("render") or {}
    mode = render.get("mode", "animation")
    if mode == "animation":
        _render_animation(scene, out / "frames", render)
    elif mode == "still":
        _render_still(scene, out / "still.png", int(render.get("still_frame", 1)))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print("EXPORT done", flush=True)


def _args() -> tuple[str, str]:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Missing motion path. Pass arguments after --")
    extra = argv[argv.index("--") + 1 :]
    if len(extra) < 2:
        raise SystemExit("Usage: apply_motion.py -- motion.json out_dir")
    return extra[0], extra[1]


def _prepare_scene(scene, data) -> None:
    fps = max(1, int(round(float(data["fps"]))))
    frames = len(data["frames"])
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = max(1, frames)
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    render = data.get("render") or {}
    scene.render.resolution_x = int(render.get("width", 640))
    scene.render.resolution_y = int(render.get("height", 360))
    scene.render.resolution_percentage = 100
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True
    samples = int(render.get("samples", 16))
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = max(1, samples)
        if hasattr(scene.eevee, "use_bloom"):
            scene.eevee.use_bloom = False
        if hasattr(scene.eevee, "use_ssr"):
            scene.eevee.use_ssr = False
        if hasattr(scene.eevee, "use_gtao"):
            scene.eevee.use_gtao = True
            scene.eevee.gtao_distance = 0.45
            scene.eevee.gtao_factor = 1.0
        if hasattr(scene.eevee, "shadow_cube_size"):
            scene.eevee.shadow_cube_size = "1024"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium Contrast"
        scene.view_settings.exposure = 0.15
    except (TypeError, AttributeError):
        pass


def _materials():
    body = _material("Body", (0.72, 0.58, 0.48, 1.0), 0.55)
    feet = _material("Feet", (0.18, 0.17, 0.19, 1.0), 0.62)
    eyes = _material("Eyes", (0.05, 0.05, 0.055, 1.0), 0.22)
    return body, feet, eyes


def _material(name, color, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        color_input = principled.inputs.get("Base Color")
        if color_input is not None:
            color_input.default_value = color
        rough_input = principled.inputs.get("Roughness")
        if rough_input is not None:
            rough_input.default_value = roughness
    return material


def _build_armature(rest) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("Mannequin")
    armature = bpy.data.objects.new("Mannequin", arm_data)
    bpy.context.scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for bone in rest:
        edit = arm_data.edit_bones.new(bone["name"])
        if bone["parent"]:
            edit.parent = arm_data.edit_bones[bone["parent"]]
            edit.use_connect = False
        edit.head = Vector(bone["head"])
        edit.tail = Vector(bone["tail"])
        edit.align_roll(Vector(bone["z_hint"]))
    bpy.ops.object.mode_set(mode="OBJECT")
    armature.data.display_type = "OCTAHEDRAL"
    armature.show_in_front = True
    _check_rest_axes(armature, rest)
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
    return armature


def _check_rest_axes(armature, rest) -> None:
    for bone in rest:
        data = armature.data.bones[bone["name"]]
        matrix = data.matrix_local.to_3x3()
        actual_y = matrix @ Vector((0.0, 1.0, 0.0))
        expected = (Vector(bone["tail"]) - Vector(bone["head"])).normalized()
        if (actual_y - expected).length > 0.05:
            print(f"WARN rest axis {bone['name']} Y error {(actual_y - expected).length:.3f}", flush=True)


def _build_meshes(armature, rest, body, feet_mat, eyes) -> None:
    armature.data.pose_position = "REST"
    _plane("Ground", 14.0, _material("Ground", (0.40, 0.42, 0.44, 1.0), 0.86))
    for bone in rest:
        material = feet_mat if bone["shape"] == "foot" else body
        parts = _shape_parts(bone)
        for name, mesh_object in parts:
            _skin(mesh_object, armature, bone["name"])
            mesh_object.data.materials.clear()
            mesh_object.data.materials.append(material)
        if bone["shape"] == "head":
            _add_face(armature, bone, body, eyes)
    armature.data.pose_position = "POSE"


def _shape_parts(bone) -> list[tuple[str, bpy.types.Object]]:
    head = Vector(bone["head"])
    tail = Vector(bone["tail"])
    radius = float(bone["radius"])
    shape = bone["shape"]
    name = bone["name"]
    parts: list[tuple[str, bpy.types.Object]] = []
    if shape == "pelvis":
        parts.append((name, _sphere(name, head, radius * 1.15, (1.15, 0.82, 0.78))))
    elif shape == "spine":
        center = (head + tail) * 0.5
        parts.append((name, _sphere(name, center, radius, (1.05, 0.78, 1.2))))
    elif shape == "chest":
        center = (head + tail) * 0.5
        parts.append((name, _sphere(name, center, radius, (1.2, 0.72, 0.95))))
    elif shape == "head":
        center = (head + tail) * 0.5
        parts.append((name, _sphere(name, center, radius, (1.0, 0.92, 1.06))))
    elif shape == "hand":
        center = head.lerp(tail, 0.55)
        parts.append((name, _sphere(name, center, radius, (0.85, 1.15, 0.55))))
    elif shape == "foot":
        parts.append((name, _box(name, head, tail, Vector(bone["z_hint"]), radius * 2.6, radius * 1.7)))
    else:
        parts.append((name, _cylinder(name, head, tail, Vector(bone["z_hint"]), radius)))
        if shape in {"limb", "clavicle"}:
            joint_radius = radius * (1.55 if shape == "clavicle" else 1.12)
            parts.append((f"{name}.Joint", _sphere(f"{name}.Joint", tail, joint_radius, (1.0, 1.0, 1.0))))
    return parts


def _add_face(armature, bone, body, eyes) -> None:
    head = Vector(bone["head"])
    tail = Vector(bone["tail"])
    center = (head + tail) * 0.5
    for side, x_pos in (("L", 0.045), ("R", -0.045)):
        eye = _sphere(f"Eye.{side}", center + Vector((x_pos, -0.125, 0.02)), 0.022, (1.0, 0.85, 1.0))
        eye.data.materials.clear()
        eye.data.materials.append(eyes)
        _skin(eye, armature, bone["name"])
    nose = _sphere("Nose", center + Vector((0.0, -0.145, -0.01)), 0.02, (0.9, 1.2, 0.8))
    nose.data.materials.clear()
    nose.data.materials.append(body)
    _skin(nose, armature, bone["name"])


def _skin(obj, armature, bone_name: str) -> None:
    group = obj.vertex_groups.new(name=bone_name)
    group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature
    modifier.use_vertex_groups = True
    obj.parent = armature


def _new_mesh(name: str, bm) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _sphere(name, center, radius, scale) -> bpy.types.Object:
    import bmesh

    bm = bmesh.new()
    transform = Matrix.Translation(center) @ Matrix.Diagonal(
        (radius * scale[0], radius * scale[1], radius * scale[2], 1.0)
    )
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0, matrix=transform)
    return _new_mesh(name, bm)


def _cylinder(name, head, tail, z_hint, radius) -> bpy.types.Object:
    import bmesh

    x_axis, y_axis, z_axis = _basis(head, tail, z_hint)
    length = max((tail - head).length, 1e-3)
    mid = (head + tail) * 0.5
    # Cone is built along local Z. Map that axis onto the bone direction.
    transform = Matrix(
        (
            (x_axis.x, z_axis.x, y_axis.x, mid.x),
            (x_axis.y, z_axis.y, y_axis.y, mid.y),
            (x_axis.z, z_axis.z, y_axis.z, mid.z),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=20,
        radius1=radius,
        radius2=radius,
        depth=length,
        matrix=transform,
    )
    return _new_mesh(name, bm)


def _box(name, head, tail, z_hint, width, height) -> bpy.types.Object:
    import bmesh

    x_axis, y_axis, z_axis = _basis(head, tail, z_hint)
    length = max((tail - head).length, 1e-3)
    mid = (head + tail) * 0.5
    transform = Matrix(
        (
            (x_axis.x * width, y_axis.x * length, z_axis.x * height, mid.x),
            (x_axis.y * width, y_axis.y * length, z_axis.y * height, mid.y),
            (x_axis.z * width, y_axis.z * length, z_axis.z * height, mid.z),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=transform)
    return _new_mesh(name, bm)


def _plane(name, size, material) -> bpy.types.Object:
    import bmesh

    bm = bmesh.new()
    transform = Matrix.Diagonal((size, size, 1.0, 1.0))
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5, matrix=transform)
    obj = _new_mesh(name, bm)
    obj.data.materials.append(material)
    return obj


def _basis(head, tail, z_hint):
    y_axis = tail - head
    if y_axis.length < 1e-8:
        y_axis = Vector((0.0, 0.0, 1.0))
    y_axis.normalize()
    z_axis = Vector(z_hint)
    z_axis = z_axis - y_axis * y_axis.dot(z_axis)
    if z_axis.length < 1e-8:
        emergency = Vector((0.0, 0.0, 1.0)) if abs(y_axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        z_axis = emergency - y_axis * y_axis.dot(emergency)
    z_axis.normalize()
    x_axis = y_axis.cross(z_axis).normalized()
    z_axis = x_axis.cross(y_axis).normalized()
    return x_axis, y_axis, z_axis


def _build_world(scene) -> None:
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.55, 0.60, 0.66, 1.0)
        background.inputs["Strength"].default_value = 0.4


def _build_camera(scene):
    camera_data = bpy.data.cameras.new("Camera")
    camera_data.lens = LENS_MM
    camera_data.clip_end = 200.0
    camera = bpy.data.objects.new("Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def _build_lights(scene) -> None:
    sun_data = bpy.data.lights.new("Key", "SUN")
    sun_data.energy = 3.4
    sun_data.angle = math.radians(8.0)
    sun_data.use_shadow = True
    sun = bpy.data.objects.new("Key", sun_data)
    sun.rotation_euler = (math.radians(52.0), math.radians(6.0), math.radians(-28.0))
    scene.collection.objects.link(sun)

    fill_data = bpy.data.lights.new("Fill", "AREA")
    fill_data.energy = 220.0
    fill_data.size = 3.0
    fill = bpy.data.objects.new("Fill", fill_data)
    fill.location = (-2.4, -1.8, 2.0)
    scene.collection.objects.link(fill)

    rim_data = bpy.data.lights.new("Rim", "AREA")
    rim_data.energy = 400.0
    rim_data.size = 2.2
    rim = bpy.data.objects.new("Rim", rim_data)
    rim.location = (0.6, 3.0, 2.6)
    scene.collection.objects.link(rim)

    target = bpy.data.objects.new("LightTarget", None)
    target.location = (0.0, 0.0, 1.05)
    scene.collection.objects.link(target)
    for light in (fill, rim):
        constraint = light.constraints.new("TRACK_TO")
        constraint.target = target
        constraint.track_axis = "TRACK_NEGATIVE_Z"
        constraint.up_axis = "UP_Y"


def _animate(scene, armature, camera, data) -> None:
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    order = [bone["name"] for bone in data["rest"]]
    parents = {bone["name"]: bone["parent"] for bone in data["rest"]}
    frames = data["frames"]
    worst = 0.0
    worst_name = ""
    for index, frame in enumerate(frames):
        scene.frame_set(index + 1)
        for pose_bone in armature.pose.bones:
            pose_bone.location = (0.0, 0.0, 0.0)
            pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pose_bone.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()
        root = Vector(frame["root"])
        for name in order:
            pose_bone = armature.pose.bones[name]
            bpy.context.view_layer.update()
            head = pose_bone.head.copy()
            if parents[name] is None:
                head = head + root
            rotation = _orientation(frame["bones"][name])
            pose_bone.matrix = _pose_matrix(rotation, head)
            bpy.context.view_layer.update()
            pose_bone.scale = (1.0, 1.0, 1.0)
            bpy.context.view_layer.update()
            aimed = (pose_bone.tail - pose_bone.head).normalized()
            error = (aimed - rotation[1]).length
            if error > worst:
                worst = error
                worst_name = name
        for pose_bone in armature.pose.bones:
            pose_bone.keyframe_insert(data_path="location", frame=index + 1)
            pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=index + 1)
            pose_bone.keyframe_insert(data_path="scale", frame=index + 1)
        hip_head = Vector(next(bone["head"] for bone in data["rest"] if bone["name"] == "Hips"))
        hip = hip_head + root
        camera.location = hip + CAM_OFFSET
        look = hip + LOOK_OFFSET
        camera.rotation_euler = (look - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.keyframe_insert(data_path="location", frame=index + 1)
        camera.keyframe_insert(data_path="rotation_euler", frame=index + 1)
        if index == 0 or (index + 1) % 15 == 0 or index + 1 == len(frames):
            print(f"POSE {index + 1}/{len(frames)}", flush=True)
    print(f"POSE direction error max {worst:.4f} on {worst_name}", flush=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def _orientation(rows):
    y_axis = Vector((rows[0][1], rows[1][1], rows[2][1]))
    if y_axis.length < 1e-8:
        y_axis = Vector((0.0, 0.0, 1.0))
    y_axis.normalize()
    z_hint = Vector((rows[0][2], rows[1][2], rows[2][2]))
    z_axis = z_hint - y_axis * y_axis.dot(z_hint)
    if z_axis.length < 1e-8:
        z_axis = Vector((0.0, -1.0, 0.0))
    z_axis.normalize()
    x_axis = y_axis.cross(z_axis).normalized()
    z_axis = x_axis.cross(y_axis).normalized()
    return x_axis, y_axis, z_axis


def _pose_matrix(axes, translation: Vector) -> Matrix:
    x_axis, y_axis, z_axis = axes
    return Matrix(
        (
            (x_axis.x, y_axis.x, z_axis.x, translation.x),
            (x_axis.y, y_axis.y, z_axis.y, translation.y),
            (x_axis.z, y_axis.z, z_axis.z, translation.z),
            (0.0, 0.0, 0.0, 1.0),
        )
    )


def _linearize_actions() -> None:
    for obj in bpy.data.objects:
        action = obj.animation_data.action if obj.animation_data else None
        if action is None:
            continue
        for curve in action.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"


def _select_export(armature) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type in {"MESH", "ARMATURE"}:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = armature


def _export_glb(path: Path, armature) -> None:
    import addon_utils

    addon_utils.enable("io_scene_gltf2")
    _select_export(armature)
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        use_selection=True,
        export_animations=True,
        export_skins=True,
        export_yup=True,
    )
    print(f"EXPORT glb {path}", flush=True)


def _export_fbx(path: Path, armature) -> None:
    import addon_utils

    addon_utils.enable("io_scene_fbx")
    _select_export(armature)
    bpy.ops.export_scene.fbx(
        filepath=str(path),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Y",
        axis_up="Z",
        path_mode="AUTO",
    )
    print(f"EXPORT fbx {path}", flush=True)


def _export_bvh(path: Path, armature, frame_count: int) -> None:
    import addon_utils

    addon_utils.enable("io_anim_bvh")
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.export_anim.bvh(
        filepath=str(path),
        frame_start=1,
        frame_end=max(1, frame_count),
        root_transform_only=True,
        global_scale=1.0,
        rotate_mode="XYZ",
    )
    print(f"EXPORT bvh {path}", flush=True)


def _render_animation(scene, frames_dir: Path, render) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(frames_dir / "frame_")
    print("RENDER animation", flush=True)
    bpy.ops.render.render(animation=True)
    print("RENDER done", flush=True)


def _render_still(scene, path: Path, frame: int) -> None:
    scene.frame_set(max(1, frame))
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(path)
    print(f"RENDER still {frame}", flush=True)
    bpy.ops.render.render(write_still=True)
    print("RENDER done", flush=True)


if __name__ == "__main__":
    main()
