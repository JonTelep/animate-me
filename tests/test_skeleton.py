from animate_me.skeleton import rest_bones, rest_frames


def test_rest_pose_is_a_single_tree_with_human_proportions():
    bones = rest_bones()
    assert sum(bone.parent is None for bone in bones) == 1
    seen = set()
    for bone in bones:
        if bone.parent is not None:
            assert bone.parent in seen
        assert bone.length() > 0.02
        seen.add(bone.name)
    head = next(bone for bone in bones if bone.name == "Head")
    assert 1.6 < head.tail[2] < 1.9
    toes = [bone for bone in bones if bone.name.startswith("Toe")]
    assert toes
    assert all(0.0 <= bone.tail[2] < 0.08 for bone in toes)


def test_rest_frames_point_along_the_bones():
    bones = rest_bones()
    frames = rest_frames(bones)
    for bone in bones:
        direction = __import__("numpy").array(bone.tail) - __import__("numpy").array(bone.head)
        direction = direction / __import__("numpy").linalg.norm(direction)
        assert __import__("numpy").dot(frames[bone.name][:, 1], direction) > 0.999
