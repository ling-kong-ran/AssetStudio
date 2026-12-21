"""Source integrity and real analytic mesh, atlas and atlas sampling through a fresh run."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from _workflow_model3d_helpers import run_context
from PIL import Image

from core_daemon import model_masters, solid_surfaces, stage_quality
from core_daemon.motion_edit import _load_glb
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.model3d import (
    assemble,
    engineering,
    game_surface,
    master_source,
    module_lods,
)
from core_daemon.workflow.model3d import deliver_steps as ds


def _build(tmp_path, monkeypatch):
    # Only Blender's file writer is replaced. Exercise the actual glTF and map packers.
    def native(store, folder, scene, check, cancel=None):
        assert folder.parent == store.stage
        assert len(scene["components"]["part"]["copies"]) == 2
        assert (folder / "part_0.npz").is_file()
        result = folder / "source.blend"
        result.write_bytes(b"native-test-content")
        return result

    monkeypatch.setattr(engineering, "_run", native)
    store = Store(tmp_path / "catalogue")
    proto = tmp_path / "prototype.glb"
    recipe = {
        "size": [0.5, 0.5, 0.5],
        "density": 1024,
        "tileSize": 512,
        "purpose": "highpoly",
        "palette": solid_surfaces.validate_palette({"coat": ["286ba1", 0.34, 0.22]}),
        "solids": [["cylinder", "coat", 0, 0, 0, 100, 100, 100, {"bevel": 3}]],
    }
    proto.write_bytes(
        solid_surfaces.export_glb(module_lods.detail_shells(recipe), recipe["palette"], tile_size=512)
    )
    design = tmp_path / "prototype.json"
    design.write_text(json.dumps(recipe), encoding="utf8")
    component = {
        "id": "part",
        "label": "Drum",
        "placements": [
            {"id": f"drum_{i}", "centerYUp": [i, 0.25, 0], "sizeYUp": recipe["size"], "rotationYDeg": 0}
            for i in (1, 2)
        ],
    }
    state = {
        "name": "M",
        "order": ["part"],
        "targetLength": 1.5,
        "inputKind": "concept",
        "components": {"part": component},
        "modulePlan": {"titles": {"m": "Module"}},
        "built": {
            "part": {
                "glbPath": str(proto),
                "sha256": file_digest(proto),
                "constructionPath": str(design),
                "constructionSha256": file_digest(design),
            }
        },
    }
    with run_context(store) as ctx:
        ctx.node_id = "join"
        state.update(assemble.join(state))
        ctx.node_id = "archive"
        state.update(ds.arc(state))
    return store, state


def test_rejected_remesh_retains_proven_game_derivative_and_gate_errors(tmp_path, monkeypatch):
    from core_daemon import deliver

    store, state = _build(tmp_path, monkeypatch)
    source = Path(state["master"]["path"])
    with run_context(store) as ctx:
        ctx.node_id = "derive"
        state.update(ds.retopo(state))
        low = state["low"]
        assert low["method"] == "analytic"
        fault = {"check": "topology", "fix": "retopo", "what": "interior_faces", "part": "drum_1"}
        state.update(qa={"passed": False, "faults": [fault]}, interfaces={"ok": False})
        decision = ds.judge_qa(state)
        assert decision["action"] == "approve" and decision["formValues"]["passed"] is False
        assert decision["formValues"]["doubts"][0]["componentId"] == "drum_1"
        state["interfaces"]["ok"] = True
        assert ds.judge_qa(state)["action"] == "revise"
        low["sampleRepairs"] = {"part": {"repaired": False}}
        assert ds.judge_qa(state)["formValues"]["passed"] is False

        def unavailable(*args, **kwargs):
            raise ds.production.QuadSolveError("failed")

        monkeypatch.setattr(deliver, "_run_blender_script", unavailable)
        state.update(qaRound=1)
        retry = ds.retopo(state)
        assert retry["low"]["reworkRejected"]
        assert retry["low"]["method"] == "analytic"
        assert retry["low"]["sha256"] == low["sha256"] == file_digest(Path(low["path"]))
        assert retry["low"]["path"] != str(source)
        assert ds.judge_qa({**state, **retry})["formValues"]["passed"] is False
    fallback = {**state, "low": {"rejected": True}}
    assert ds._internal_joint_mesh(fallback, source)
    other = tmp_path / "unrelated.glb"
    other.write_bytes(b"other")
    assert not ds._internal_joint_mesh(fallback, other)
    assert not ds._internal_joint_mesh({"low": {"rejected": True}}, source)


def test_internal_repair_accepts_large_bound_master_only(tmp_path, monkeypatch):
    from core_daemon import delivery_audit
    from core_daemon import store as limits

    store, state = _build(tmp_path, monkeypatch)
    master = state["master"]
    path = Path(master["path"])
    normal = delivery_audit.audit_delivery(path)
    high = delivery_audit.audit_master_geometry(path)
    assert normal["degenerateTriangles"] == high["degenerateTriangles"]
    assert normal["triangles"] == high["triangles"]
    assert [(r["name"], r["pivot"]) for r in normal["nodes"]] == [(r["name"], r["pivot"]) for r in high["nodes"]]
    assert high["topology"]["metrics"]["triangleBudget"] is None
    monkeypatch.setattr(limits, "MAX_GLB_BYTES", path.stat().st_size - 1)
    with pytest.raises(Problem):
        delivery_audit.audit_delivery(path)
    with run_context(store) as ctx:
        ctx.node_id = "repair"
        result = ds.repair(state)
        assert result["repaired"]["skipped"]
        assert Path(result["repaired"]["path"]) == path
        with pytest.raises(Problem):
            ds.repair({"master": {k: master[k] for k in ("path", "sha256")}})
        monkeypatch.setattr(limits, "MAX_AUTHORING_BYTES", path.stat().st_size - 1)
        with pytest.raises(Problem):
            ds.repair(state)
    assert file_digest(path) == master["sha256"]


def test_rederive_from_archived_sources_without_worker_files(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    m = state["master"]
    key = m["assetId"]
    assert model_masters.describe(store, key)["available"]
    paths = {name: Path(m[name + "Path"]) for name in ("preview", "recipe", "engineering", "exchange")}
    original = {k: file_digest(p) for k, p in paths.items()}
    assert paths["engineering"].suffix == ".blend"
    assert paths["exchange"].suffix == ".glb"
    bundle = master_source.load_recipe(m, Path(m["path"]))
    assert "geometrySha256" in bundle["recipes"]["part"]
    contents = paths["exchange"].read_bytes()
    assert b"KHR_texture_basisu" not in contents
    for name, (at, length) in bundle["sourceAssets"]["views"].items():
        data = contents[at : at + length]
        assert sha256(data).hexdigest() + ".png" == name
        with Image.open(BytesIO(data)) as img:
            assert img.format == "PNG" and img.width == img.height == 1024
    for key1 in ("glbPath", "constructionPath"):
        Path(state["built"]["part"][key1]).unlink()
    Path(state["assembly"]["glbPath"]).unlink()
    Path(m["path"]).unlink()

    for platform in ("mobile", "pc"):
        x = {
            "inputKind": "model",
            "sourceAssetId": key,
            "deriveFromMaster": True,
            "platform": platform,
            "name": "Derived",
            "engines": ["generic"],
            "budget": {"source": "user", "maxTriangles": 2000, "category": "prop"},
        }
        with run_context(Store(store.root)) as ctx:
            ctx.node_id = "restore_" + platform
            x.update(ds.arc(x))
            assert x["master"]["recipeSha256"] == m["recipeSha256"]
            x["repaired"] = {"path": x["master"]["path"]}
            ctx.node_id = "derive_" + platform
            x.update(ds.retopo(x))
            assert x["low"]["method"] == "analytic"
            assert x["low"]["triangles"] < x["low"]["sourceTriangles"]
            for key2, step in (("uv", game_surface.low_uv), ("bake", ds.bake), ("paint", game_surface.paint)):
                ctx.node_id = key2 + platform
                x.update(step(x))
            assert len(x["baked"]["prototypes"]) == 1 and len(x["baked"]["parts"]) == 2
            glb = Path(x["baked"]["path"])
            doc = _load_glb(glb)
            assert all(material["normalTexture"]["texCoord"] == 1 for material in doc.gltf["materials"])
            assert stage_quality.check_uvs(glb, platform=platform)["metrics"]["bakeAtlases"][0]["ok"]
            assert not x["baked"]["pendingPaint"]
            assert original == {k: file_digest(p) for k, p in paths.items()}


def test_invalid_ambiguous_or_overwritten_asset_cannot_be_silently_used(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    m = state["master"]
    root = Path(m["recipePath"]).parent
    raw = Path(m["recipePath"]).read_bytes() + b" "
    master_source._publish(root / (sha256(raw).hexdigest() + ".json"), raw)
    assert not model_masters.describe(store, m["assetId"])["available"]
    assert model_masters._read(root, m["recipeSha256"])[1] == m["recipeSha256"]
    with pytest.raises(Problem):
        model_masters._read(root, "0" * 64)
    resolved = master_source.archive({}, store, Path(m["path"]), m["sha256"], version=m["recipeSha256"])
    assert resolved["recipeSha256"] == m["recipeSha256"]
    immutable = Path(m["engineeringPath"])
    with pytest.raises(Problem):
        master_source._publish(immutable, b"do not replace")
    assert file_digest(immutable) == m["engineeringSha256"]
    immutable.write_bytes(b"damage")
    with pytest.raises(Problem) as exc:
        master_source.check_master(m)
    assert exc.value.code == "MASTER_INTEGRITY"
    with pytest.raises(Problem):
        master_source.source_root(store, "../escape")
