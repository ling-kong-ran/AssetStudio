"""Touch-ups of a finished model that never change the original: parts, textures, joints (core_daemon/workflow/edits.py)."""

from __future__ import annotations

import base64
import struct
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from glb_fixture import GlbBuilder, placed, quaternion, rotation, unpack_glb, world_matrix
from core_daemon.store import Problem, Store, inspect_glb_bytes_meta
from core_daemon.workflow import edits

BOX_FACES = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5]


def corners(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                     [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])


# The boxes of the two parts, in their own space.
BOXES = {"Child": corners((0, 0, 0), (0.4, 0.3, 0.2)), "StandAlone": corners((-0.3, 0, -0.2), (0.3, 0.3, 0.2))}


def png(image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def flat(color, size=64, mode="RGB"):
    return Image.new(mode, (size, size), color)


def model(image=None, *, data_uri=False, shared=False, parent=None, child=None, alone=None) -> bytes:
    """Parent > Child and StandAlone. Both parts show `image`, whose bytes lie between the two meshes, so replacing it
    moves everything behind it; `shared` gives the second part a material of its own with the same texture."""
    raw = png(image or flat((30, 80, 180, 255), mode="RGBA"))
    uvs = [[0, 0], [1, 0], [1, 1], [0, 1]] * 2
    glb = GlbBuilder()
    first = glb.primitive({"pos": BOXES["Child"], "uvs": uvs, "faces": BOX_FACES}, material=0)
    source = {"uri": data_url(raw)} if data_uri else {"bufferView": glb.view(raw)}
    second = glb.primitive({"pos": BOXES["StandAlone"], "uvs": uvs, "faces": BOX_FACES}, material=int(shared))
    names = ["PaintMat", "TrimMat"] if shared else ["PaintMat"]
    return glb.pack(
        [{"name": "Parent", "children": [1], **(parent or {})}, {"name": "Child", "mesh": 0, **(child or {})},
         {"name": "StandAlone", "mesh": 1, **(alone or {})}],
        [first, second], textures=[{"source": 0}], images=[{**source, "mimeType": "image/png"}],
        materials=[{"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}} for name in names])


def texture(raw: bytes, mode: str = "RGB") -> np.ndarray:
    gltf, data = unpack_glb(raw)
    entry = gltf["images"][0]
    if "uri" in entry:
        encoded = base64.b64decode(entry["uri"].split(",", 1)[1])
    else:
        view = gltf["bufferViews"][entry["bufferView"]]
        encoded = data[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
    return np.asarray(Image.open(BytesIO(encoded)).convert(mode))


def part_op(ident, part, **params):
    return {"id": ident, "tool": "part", "target": {"part": part}, "params": params}


def joint_op(ident, part, **params):
    return {"id": ident, "tool": "joint", "target": {"part": part}, "params": params}


def paint_op(ident, *strokes, material="PaintMat", **extra):
    return {"id": ident, "tool": "texture", "target": {"material": material, "slot": "baseColor"},
            "strokes": list(strokes), **extra}


def dab(uv, size, color=None, *, tool="brush", hardness=1.0, opacity=1.0, scale=1.0, **extra):
    return {"tool": tool, "size": size, "hardness": hardness, "opacity": opacity, "points": [{"uv": uv, "uvPerMetre": scale}],
            **({"color": color} if color else {}), **extra}


def edit(tmp_path, raw: bytes, ops, out: str = "out"):
    source = tmp_path / "source.glb"
    source.write_bytes(raw)
    result = edits.apply_to_glb(source, ops, tmp_path / out)
    assert source.read_bytes() == raw
    return result, Path(result["path"]).read_bytes()


def layer(tmp_path, out: str = "out") -> np.ndarray:
    """The one layer file an edit leaves beside the model."""
    file, = (tmp_path / out).glob("*.png")
    return np.asarray(Image.open(file).convert("RGBA"))


# ---------------------------------------------------------------- the file


@pytest.mark.parametrize("data_uri", [False, True])
def test_a_model_without_enabled_edits_is_written_back_unchanged(tmp_path, data_uri):
    raw = model(data_uri=data_uri, child={"translation": [0.2, 0.1, 0.0]}, parent={
        "translation": [1.0, 0.5, -0.25], "rotation": quaternion((0, 1, 0), 45), "scale": [1.5] * 3})
    off = [part_op("off1", "Child", translate=[5.0, 0.0, 0.0], mirrorCopy=True), paint_op("off2", dab([0.5, 0.5], 0.5, [255, 0, 0]))]
    result, after = edit(tmp_path, raw, [{**op, "enabled": False} for op in off])
    assert result["applied"] == result["reconfirm"] == []
    assert unpack_glb(after) == unpack_glb(raw)
    assert inspect_glb_bytes_meta(after)["mesh_count"] == 2


def test_a_bigger_image_moves_the_data_behind_it_and_nothing_is_lost(tmp_path):
    raw = model(flat((10, 20, 30, 255), mode="RGBA"))
    noisy = np.random.default_rng(7).integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    noisy[..., 3] = 255
    path = edits.save_layer(SimpleNamespace(root=tmp_path / "store"), "run_1", data_url(png(Image.fromarray(noisy))))
    result, after = edit(tmp_path, raw, [paint_op("grow", layerPath=str(path))])
    assert result["applied"] == ["grow"] and inspect_glb_bytes_meta(after)["mesh_count"] == 2
    assert np.array_equal(texture(after, "RGBA"), noisy)

    (old, old_data), (new, new_data) = unpack_glb(raw), unpack_glb(after)
    assert new["buffers"][0]["byteLength"] == len(new_data)
    image = old["images"][0]["bufferView"]
    assert new["bufferViews"][image]["byteLength"] > old["bufferViews"][image]["byteLength"]
    for index, (a, b) in enumerate(zip(old["bufferViews"], new["bufferViews"], strict=True)):
        if index != image:
            start, moved = a["byteOffset"], b["byteOffset"]
            assert moved % 4 == 0 and (moved > start) == (index > image), index
            assert new_data[moved:moved + b["byteLength"]] == old_data[start:start + a["byteLength"]], index


# ---------------------------------------------------------------- parts


@pytest.mark.parametrize("part, nodes, one_op", [
    pytest.param("StandAlone", {"alone": {"translation": [2.0, 1.0, -0.5], "rotation": quaternion((0, 0, 1), 20),
                                          "scale": [1.0, 1.5, 0.5]}}, True, id="root-in-one-op"),
    *(pytest.param("Child", {
        "parent": {"translation": [1.5, -0.5, 2.0], "rotation": quaternion((0, 1, 0), degrees), "scale": scale},
        "child": {"translation": [0.3, 0.4, -0.2], "rotation": quaternion((1, 0, 0), 25), "scale": [1.2, 0.8, 1.0]},
    }, False, id=name) for name, scale, degrees in (("child-of-a-scaled-parent", [2.0, 2.0, 2.0], 90),
                                                    ("child-of-a-stretched-parent", [2.0, 0.5, 3.0], 37))),
])
def test_a_part_moves_turns_and_scales_about_its_own_origin(tmp_path, part, nodes, one_op):
    raw = model(**nodes)
    move, turn, scale = [0.75, -0.4, 0.3], quaternion((0, 0, 1), 60), [1.5, 2.0, 0.5]
    params = {"translate": move, "rotate": turn, "scale": scale}
    ops = [part_op("all", part, **params)] if one_op else [part_op(key, part, **{key: params[key]}) for key in params]
    result, after = edit(tmp_path, raw, ops)
    assert result["applied"] == [op["id"] for op in ops]
    (old, _), (new, _) = unpack_glb(raw), unpack_glb(after)
    assert new["nodes"][0] == old["nodes"][0]
    before, now = world_matrix(old, part), world_matrix(new, part)
    # The rotation is about the model's axes; the scale multiplies the part's own scale.
    expected = BOXES[part] @ (rotation(turn) @ before[:3, :3] @ np.diag(scale)).T + before[:3, 3] + move
    assert np.allclose(now[:3, 3], before[:3, 3] + move, atol=1e-5)
    assert np.allclose(placed(now, BOXES[part]), expected, atol=1e-5)


def test_a_mirrored_copy_is_a_new_part_on_the_other_side_with_the_same_mesh(tmp_path):
    raw = model(child={"translation": [0.4, 0.0, 0.1]}, parent={
        "translation": [1.0, 0.2, 0.0], "rotation": quaternion((0, 1, 0), 30), "scale": [1.5] * 3})
    _, after = edit(tmp_path, raw, [part_op("m1", "Child", mirrorCopy=True)])
    (old, old_data), (new, new_data) = unpack_glb(raw), unpack_glb(after)
    assert new_data == old_data and len(new["nodes"]) == len(old["nodes"]) + 1
    original, copy = (placed(world_matrix(new, name), BOXES["Child"]) for name in ("Child", "Child_mirror"))
    assert np.allclose(copy, original * [-1, 1, 1], atol=1e-5)


def test_a_turn_and_a_scale_give_the_same_part_in_either_order(tmp_path):
    raw = model(alone={"translation": [1.5, 0.0, 0.0]})
    ops = [part_op("turn", "StandAlone", rotate=quaternion((0, 1, 0), 90)), part_op("scale", "StandAlone", scale=[3.0, 1.0, 1.0])]
    one, other = (placed(world_matrix(unpack_glb(edit(tmp_path, raw, order, name)[1])[0], "StandAlone"), BOXES["StandAlone"])
                  for name, order in (("a", ops), ("b", ops[::-1])))
    assert np.allclose(one, other, atol=1e-5)
    assert np.ptp(one, axis=0)[[0, 2]] == pytest.approx([0.4, 1.8], abs=1e-4)


# ---------------------------------------------------------------- textures


@pytest.mark.parametrize("data_uri", [False, True])
def test_a_brush_dab_has_the_place_size_hardness_and_opacity_it_was_given(tmp_path, data_uri):
    raw = model(flat((20, 40, 200), 128), data_uri=data_uri)
    red = dab([0.25, 0.75], 0.25, [240, 20, 10], scale=0.5)
    red["points"][0].update(pos=[0.0, 0.0, 0.0], normal=[0.0, 1.0, 0.0])
    op = paint_op("dabs", red, dab([0.75, 0.25], 0.5, [10, 230, 30], hardness=0.0, scale=0.5),
                  dab([0.25, 0.25], 0.375, [220, 200, 0], opacity=0.5, scale=0.5))
    result, after = edit(tmp_path, raw, [op])
    assert result["applied"] == ["dabs"]
    final, alpha = texture(after), layer(tmp_path)[..., 3].astype(int)

    assert tuple(final[96, 32]) == tuple(final[96, 39]) == (240, 20, 10) and alpha[96, 39] == 255
    assert tuple(final[96, 41]) == (20, 40, 200) and alpha[96, 41] == 0
    centre, middle, outer, outside = alpha[32, [96, 104, 108, 114]]
    assert centre >= 250 and 90 <= middle <= 165 and 10 <= outer < middle and outside == 0
    assert 126 <= alpha[32, 32] <= 129 and tuple(final[32, 32]) == pytest.approx((120, 120, 100), abs=2)
    if data_uri:
        gltf, data = unpack_glb(after)
        assert gltf["images"][0]["uri"].startswith("data:image/png;base64,") and data == unpack_glb(raw)[1]

    point = edits.clean_ops([op], node_names=set(), materials={"PaintMat"})[0]["strokes"][0]["points"][0]
    assert point["pos"] == [0.0, 0.0, 0.0] and point["normal"] == [0.0, 1.0, 0.0]


def test_an_eraser_clears_the_layer_and_a_clone_copies_what_is_seen(tmp_path):
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    base[:, :32], base[:, 32:] = (40, 40, 40), (10, 240, 30)
    imported = np.zeros((64, 64, 4), dtype=np.uint8)
    imported[48:60, 4:20] = (220, 20, 200, 255)
    path = edits.save_layer(SimpleNamespace(root=tmp_path / "store"), "run_1", data_url(png(Image.fromarray(imported))))

    def erase(uv, size):
        return dab(uv, size, tool="eraser")

    def clone(uv):
        return dab(uv, 0.1875, tool="clone", cloneOffsetUv=[0.5, 0.0])

    result, after = edit(tmp_path, model(Image.fromarray(base)), [
        paint_op("import", layerPath=path),
        paint_op("brush", dab([0.5, 0.5], 0.375, [250, 20, 20]), dab([0.75, 0.75], 0.25, [250, 230, 10])),
        paint_op("erase", erase([0.5, 0.5], 0.1875), erase([8.5 / 64, 54.5 / 64], 0.125), erase([50.5 / 64, 10.5 / 64], 0.125)),
        paint_op("clone", clone([0.25, 0.25]), clone([0.25, 0.75])),
    ])
    assert result["applied"] == ["import", "brush", "erase", "clone"]
    final, alpha = texture(after), layer(tmp_path)[..., 3]
    for name, at, color in (
        ("erased, left half", (32, 31), (40, 40, 40)), ("erased, right half", (32, 32), (10, 240, 30)),
        ("erased from the import", (54, 8), (40, 40, 40)), ("brush beside the eraser", (40, 32), (250, 20, 20)),
        ("eraser on nothing", (10, 50), (10, 240, 30)), ("imported", (54, 16), (220, 20, 200)),
        ("clone of the base", (16, 16), (10, 240, 30)), ("clone of the brush", (48, 16), (250, 230, 10)),
    ):
        assert tuple(final[at]) == color, name
        assert alpha[at] == 0 or not name.startswith("erased"), name


def test_shared_texture_used_by_two_materials_changed_once_and_noted(tmp_path):
    result, after = edit(tmp_path, model(flat((50, 50, 50)), shared=True), [
        paint_op("s1", dab([0.25, 0.5], 0.25, [255, 0, 0])),
        paint_op("s2", dab([0.75, 0.5], 0.25, [0, 255, 0]), material="TrimMat")])
    assert result["applied"] == ["s1", "s2"]
    layer(tmp_path)
    note, = result["notes"]
    assert "PaintMat" in note and "TrimMat" in note
    assert len(unpack_glb(after)[0]["images"]) == 1
    assert tuple(texture(after)[32, 16]) == (255, 0, 0) and tuple(texture(after)[32, 48]) == (0, 255, 0)


# ---------------------------------------------------------------- checking the records


@pytest.mark.parametrize("ops, named", [
    pytest.param([joint_op("j", "Lid", type="hinge", axis="NOT_AN_AXIS", range=[-90, 0])], "axis", id="unknown-axis"),
    pytest.param([joint_op("j", "Lid", type="spin", axis=[0, 0, 0])], "axis", id="zero-axis"),
    pytest.param([joint_op("a", "Body", type="spin", axis="Y", parent="Lid"),
                  joint_op("b", "Lid", type="spin", axis="Y", parent="Body")], "Body -> Lid -> Body", id="loop-of-parents"),
])
def test_a_joint_the_rules_do_not_allow_is_refused(ops, named):
    def clean(ops):
        return edits.clean_ops(ops, node_names={"Body", "Lid"}, materials=set())

    good, = clean([joint_op("j1", "Lid", type="hinge", axis="X", range=[-100, 0], parent="Body")])
    assert good["status"] == "ok"
    with pytest.raises(Problem, match=named) as err:
        clean(ops)
    assert err.value.status == 422 and err.value.code == "INVALID_JOINT"


def test_unknown_part_or_material_marked_reconfirm_while_other_ops_apply(tmp_path):
    ops = [part_op("bad_part", "GonePart", translate=[1.0, 0.0, 0.0]),
           part_op("good_part", "StandAlone", translate=[0.0, 2.0, 0.0]),
           paint_op("bad_mat", dab([0.5, 0.5], 0.2, [255, 255, 255]), material="GoneMat"),
           paint_op("good_mat", dab([0.5, 0.5], 0.25, [0, 200, 255])),
           joint_op("bad_joint", "GoneJointPart", type="spin", axis="Y")]
    cleaned = edits.clean_ops(ops, node_names={"Parent", "Child", "StandAlone"}, materials={"PaintMat"})
    assert {op["id"]: op["status"] for op in cleaned} == {
        op["id"]: "reconfirm" if op["id"].startswith("bad") else "ok" for op in ops}

    result, after = edit(tmp_path, model(flat((10, 10, 10))), ops)
    assert result["reconfirm"] == ["bad_part", "bad_mat", "bad_joint"] and len(result["notes"]) == 3
    assert result["applied"] == ["good_part", "good_mat"]
    assert np.allclose(world_matrix(unpack_glb(after)[0], "StandAlone")[:3, 3], [0.0, 2.0, 0.0], atol=1e-5)
    assert tuple(texture(after)[32, 32]) == (0, 200, 255)


@pytest.mark.parametrize("tools, step", [
    ("", None), ("-part", None), ("part", "join"), ("texture", "join"), ("part texture", "join"), ("joint", "iface"),
    ("-part joint", "iface"), ("part joint", "join"), ("texture joint", "join"),
])
def test_edits_rerun_from_the_earliest_step_they_change(tools, step):
    ops = [{"id": name, "tool": name.strip("-"), "enabled": not name.startswith("-")} for name in tools.split()]
    assert edits.rerun_from(ops) == step


# ---------------------------------------------------------------- the library


def test_apply_to_asset_creates_derived_version_and_leaves_old_unchanged(tmp_path):
    store = Store(tmp_path / "library")
    raw = model(flat((80, 90, 100)), child={"translation": [0.0, 0.3, -0.2]})
    old = store.import_bytes(raw, "prop.glb", source="local", category="scene_prop", tags=["test"])["id"]
    old_bytes = store.read_asset_bytes(old)
    result = edits.apply_to_asset(store, old, [
        part_op("a_part", "Child", translate=[0.0, 0.1, 0.0]), paint_op("a_tex", dab([0.5, 0.5], 0.25, [250, 120, 30])),
        joint_op("a_joint", "Child", type="hinge", axis="X", range=[-90, 0], parent="StandAlone"),
        part_op("a_missing", "MissingNode", translate=[1, 0, 0])])
    new = result["assetId"]
    assert result["applied"] == ["a_part", "a_tex", "a_joint"] and result["reconfirm"] == ["a_missing"]
    row = next(asset for asset in store.list_assets() if asset["id"] == new)
    assert row["parentAssetId"] == old and row["source"] == "edit"
    history = store.history(new)
    assert len(history) >= 2 and history[0]["asset"] == new and history[0]["operation"]["kind"] == "edit"
    assert [op["id"] for op in history[0]["operation"]["edits"]] == ["a_part", "a_tex", "a_joint", "a_missing"]
    after = store.read_asset_bytes(new)
    assert np.allclose(world_matrix(unpack_glb(after)[0], "Child")[:3, 3], [0.0, 0.4, -0.2], atol=1e-5)
    assert tuple(texture(after)[32, 32]) == (250, 120, 30)
    joint, = store.joints(new)
    assert (joint["name"], joint["type"], joint["parent"]) == ("Child", "hinge", "StandAlone")

    # A joint alone also makes a version of its own.
    spun = edits.apply_to_asset(store, old, [joint_op("j_only", "Child", type="spin", axis="Y", parent="StandAlone")])
    assert spun["applied"] == ["j_only"] and store.joints(spun["assetId"])[0]["type"] == "spin"
    assert len({old, new, spun["assetId"]}) == 3
    assert store.read_asset_bytes(old) == old_bytes and store.joints(old) == []


def test_only_a_png_layer_of_a_sane_size_can_be_saved_and_only_a_saved_one_imported(tmp_path):
    store = Store(tmp_path / "layers")
    good = png(Image.new("RGBA", (32, 32), (10, 200, 30, 180)))
    saved = Path(edits.save_layer(store, "run_abc", data_url(good)))
    assert saved.resolve().is_relative_to((store.root / "workflow_edits").resolve()) and saved.read_bytes() == good

    buffer = BytesIO()
    flat((100, 50, 25), 16).save(buffer, format="JPEG")
    jpeg = buffer.getvalue()
    huge = bytearray(good)
    struct.pack_into(">II", huge, 16, 20000, 20000)
    for name, url in {
        "empty": "", "no data URL": "not-a-data-url", "web address": "https://example.com/layer.png",
        "bare base64": base64.b64encode(good).decode("ascii"), "jpeg": data_url(jpeg, "image/jpeg"),
        "jpeg called png": data_url(jpeg), "too wide": data_url(png(Image.new("RGBA", (16385, 2)))),
        "header claims a huge size": data_url(bytes(huge)),
    }.items():
        with pytest.raises(Problem) as err:
            edits.save_layer(store, "run_abc", url)
        assert err.value.status == 422, name

    stranger = tmp_path / "secret.png"
    stranger.write_bytes(good)
    with pytest.raises(Problem) as err:
        edits.clean_ops([paint_op("x", layerPath=str(stranger))], node_names=set(), materials={"PaintMat"})
    assert err.value.code == "INVALID_LAYER_PATH"
