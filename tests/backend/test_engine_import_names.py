"""Check the standalone Blueprint importer with GLB node and data-block names."""

import json
import runpy
import struct
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.setitem(sys.modules, "unreal", Mock())
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "bridges/unreal/import_parts.py"))


def _write(path, indices=(1, 0)):
    doc = {
        "nodes": [
            {"name": "East", "mesh": indices[0], "translation": [1, 2, 3]},
            {"name": "West", "mesh": indices[1]},
        ],
        "meshes": [{"name": "Case_mesh"}, {"name": "Case_mesh.001"}],
    }
    chunk = json.dumps(doc).encode()
    chunk += b" " * (-len(chunk) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(chunk), len(chunk), b"JSON") + chunk)
    return path


def _mesh(name):
    item = Mock()
    item.get_name.return_value = name
    return item


def test_mapped_by_mesh_index_not_import_order(bridge, tmp_path):
    names = {}
    positions = bridge["translations"](_write(tmp_path / "test.glb"), mesh_names=names)
    assert positions["East"] == [100, 300, 200]
    assert names == {"West": "Case_mesh", "East": "Case_mesh_001"}
    for west, east in (("Case_mesh", "Case_mesh_001"), ("West", "East")):
        a, b = _mesh(west), _mesh(east)
        assert bridge["match_meshes"]([a, b], names) == {"East": b, "West": a}


def test_rejects_shared_mesh_ambiguous_or_missing_names(bridge, tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        bridge["translations"](_write(tmp_path / "test.glb", (0, 0)))
    for inputs in (["A", "B"], ["C", "c"], ["A", "C"], ["A"]):
        with pytest.raises(RuntimeError):
            bridge["match_meshes"]([_mesh(name) for name in inputs], {"A": "B", "B": "A"})


def test_ue_metadata_copy_preserves_licence_geometry_and_binary_chunks(bridge, tmp_path):
    ue = bridge["ue"]
    ue.Paths.convert_relative_path_to_full.return_value = str(tmp_path / "project")
    read = bridge["_read_glb_json"]
    prepare = bridge["_interchange_source"]
    src = _write(tmp_path / "test.glb")
    doc, _ = read(src)
    extras = {"assetstudio": {"licence": "non-commercial"}, "note": "材质",
              "studioLayers": {"samples": 16}, "active": False, "test": [0, 1]}
    doc["asset"] = {"version": "2.0", "extras": extras}
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    data = struct.pack("<I4s", 8, b"BIN\0") + bytes(range(8))
    contents = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(raw) + len(data), len(raw), b"JSON") + raw + data
    src.write_bytes(contents)
    parsed, size = read(src)
    bridge["translations"](src)
    ue.log.assert_called_once_with(bridge["NON_COMMERCIAL_NOTICE"])
    result = prepare(src, parsed, size)
    assert prepare(src, parsed, size) != result
    assert src.read_bytes() == contents and doc == parsed
    assert result.name == src.name
    converted, size = read(result)
    assert result.read_bytes()[20 + size:] == data
    assert converted["meshes"] == doc["meshes"]
    assert prepare(result, converted, size) == result
    for name, value in converted["asset"]["extras"].items():
        assert isinstance(value, str)
        assert (value if name == "note" else json.loads(value)) == extras[name]
    assert set(converted["asset"]["extras"]) == set(extras)
    ue.log.reset_mock()
    bridge["translations"](result)
    ue.log.assert_called_once_with(bridge["NON_COMMERCIAL_NOTICE"])
