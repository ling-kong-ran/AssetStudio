"""What of a model was changed beside the marked parts (core_daemon/model_limit.py)."""

import json
import struct

import pytest

from core_daemon import model_limit
from joint_fixtures import box, write_glb

ROW = {"Post": 0, "Wheel": 1, "Wheel.001": 2, "Door": 3}


def _model(path, places, *, names=None, order=None):
    """Boxes in a row. `names`: node name -> the name it gets in the file, which may be there twice; `order`: of the nodes."""
    write_glb(path, {name: (box((x, 0, 0), (x + .5, .5, .5)), (0, 0, 0)) for name, x in places.items()})
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + size])
    for material in doc["materials"]:
        material["pbrMetallicRoughness"]["baseColorFactor"] = [.5, .5, .5, 1]
    doc["nodes"] = [doc["nodes"][i] for i in order or range(len(places))]
    for node in doc["nodes"]:
        node["name"] = (names or {}).get(node["name"], node["name"])
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    rest = raw[20 + size:]
    path.write_bytes(raw[:8] + struct.pack("<II4s", 20 + len(head) + len(rest), len(head), b"JSON") + head + rest)
    return path


def test_only_what_is_not_marked_and_changed_is_named(tmp_path):
    before = _model(tmp_path / "a.glb", ROW)
    after = _model(tmp_path / "b.glb", {**ROW, "Door": 3.2, "Post": -.1})
    assert model_limit.strayed(before, after, ["Door"]) == ["Post"]
    assert model_limit.strayed(before, after, ["Door", "Post"]) == []
    assert model_limit.strayed(before, _model(tmp_path / "c.glb", {name: ROW[name] for name in ("Post", "Wheel", "Door")}), ["Door"]) == ["Wheel.001"]


@pytest.mark.parametrize("order", [None, [0, 2, 1, 3], [3, 2, 1, 0]])
def test_parts_with_the_same_name_are_told_apart_by_what_they_are(tmp_path, order):
    twice = {"Wheel.001": "Wheel"}
    before = _model(tmp_path / "a.glb", ROW, names=twice)
    assert model_limit.strayed(before, _model(tmp_path / "b.glb", ROW, names=twice, order=order), ["Door"]) == []
    assert model_limit.strayed(before, _model(tmp_path / "c.glb", {**ROW, "Wheel": 1.2}, names=twice, order=order), ["Door"]) == ["Wheel"]


def test_a_mark_that_the_original_does_not_have_is_an_error(tmp_path):
    before = _model(tmp_path / "a.glb", ROW)
    with pytest.raises(ValueError, match="Window"):
        model_limit.strayed(before, before, ["Door", "Window"])
