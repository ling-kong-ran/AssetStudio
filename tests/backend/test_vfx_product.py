"""Coverage for AI-first routing, a frozen evaluation protocol, and paid API delivery."""

import io
from pathlib import Path
import json
import zipfile
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from core_daemon import (
    vfx_design,
)
from core_daemon.api import create_app
from core_daemon.store import Store
from cloud_fixture import served_cloud, sign_in  # noqa: F401
from scripts import vfx_holdout
from vfx_designs import synthetic


@pytest.mark.parametrize("protocol", ["openai", "ollama", "anthropic", "gemini"])
def test_configured_model_receives_inline_contact_sheet(monkeypatch, protocol):
    from core_daemon import vfx_model

    cfg = dict(
        protocol=protocol,
        model="vision",
        apiKey="example-key",
        baseUrl="https://example.invalid",
    )

    def post(url, body, headers, timeout):
        assert timeout == 15 and cfg["apiKey"] not in url
        assert "cGl4ZWxz" in json.dumps(body) and "tools" not in body
        reply = '{"ok":true}'
        if protocol == "anthropic":
            return 200, {"content": [{"text": reply}]}, ""
        if protocol == "gemini":
            return 200, {"candidates": [{"content": {"parts": [{"text": reply}]}}]}, ""
        return 200, {"choices": [{"message": {"content": reply}}]}, ""

    monkeypatch.setattr(vfx_model.ai_keys, "_http_post_json", post)
    assert vfx_model.request(cfg, "study", timeout=15, study_png=b"pixels") == {
        "ok": True
    }


def test_technical_review_catches_a_single_frame_pulse():
    graph = vfx_design.assemble(dict(version=1, frames=60, loop=False, radius=3, seed=0), [vfx_design.part("ring")])
    graph["layers"][0]["nodes"][0]["keys"]["opacity"] = [
        dict(frame=f, value=v) for f, v in ((0, 0), (15, 0), (16, 1), (17, 0), (60, 0))
    ]
    check = vfx_holdout.vfx_raster.review(graph)
    assert not check["missing"] and check["changes"]
    assert any(s["frame"] == 16 and s["pixels"] > 0 for s in check["frames"])


def test_blind_suite_does_not_reuse_layers():
    digest, cases = vfx_holdout.suite(vfx_holdout.SUITE)
    assert len(cases) == 16 and digest == vfx_holdout.SHA
    g = vfx_design.assemble(
        dict(version=1, frames=60, loop=False, radius=3, seed=0),
        [vfx_design.part("ring", tone="deep"), vfx_design.part("ring")],
    )
    req = [{"shape": "ring"}, {"tone": "deep", "shape": ["ring", "glow"]}]
    assert vfx_holdout.match_requirements(g["layers"], req) == {0, 1}
    assert len(vfx_holdout.match_requirements(g["layers"][:1], req)) == 1


def test_recorded_model_scores_reproduce_without_network():
    digest, cases = vfx_holdout.suite(vfx_holdout.SUITE)
    path = Path(__file__).resolve().parent / "data" / "agy.json"
    report = json.loads(path.read_text("utf8"))
    assert report["suite"] == digest
    complete = returned = 0
    for case, row in zip(cases, report["results"], strict=True):
        assert case["id"] == row["id"]
        if row["planner"] != "agy":
            assert "plan" not in row
            continue
        result = vfx_holdout.score(row["plan"], case["expect"])
        assert all(row[key] == value for key, value in result.items())
        returned += 1
        complete += result["complete"]
    assert returned == report["summary"]["returned"]
    assert complete == report["summary"]["complete"]


def test_native_api_packs_a_placed_design(tmp_path, served_cloud):  # noqa: F811
    """An effect placed in a scene carries its own design (a cloud preset or the user's own); engine packages are a
    member export and nothing else gates the design."""
    store = Store(tmp_path / "client")
    item = synthetic("shield")
    original = deepcopy(item["graph"])
    body = dict(name="archive", items=[dict(kind=item["kind"], category=item["category"], graph=item["graph"],
                                            color=item["color"], assetId="vfx.synthetic")])
    with TestClient(
        create_app(store, "test"), headers={"Authorization": "Bearer test"}
    ) as client:
        native = "/production/vfx/native/unity"
        # The user's own design (no preset reference) exports signed out too; the package carries the licence mark.
        own = dict(name="archive", items=[{k: v for k, v in body["items"][0].items() if k != "assetId"}])
        assert client.post(native, json=own).status_code == 200
        # A cloud preset reference cannot be priced signed out, so it is not treated as free: sign in first.
        signed_out = client.post(native, json=body)
        assert signed_out.status_code == 401 and signed_out.json()["code"] == "AUTH_REQUIRED"
        sign_in(served_cloud, store, plan="commercial", credits=500)
        result = client.post(native, json=body)
        assert result.status_code == 200
        with zipfile.ZipFile(io.BytesIO(result.content)) as z:
            names = z.namelist()
            assert len(set(names)) == len(names)
            source = json.loads(
                z.read(next(n for n in names if n.endswith("source.json")))
            )
            assert source["graph"] == original
            assert (
                client.post("/production/vfx/source", json=source).json()["graph"]
                == original
            )
        # Only an explicitly authored graph can export; a bare kind, old fixed-layer graph, or empty layers are refused.
        body["items"] = [{"kind": "mist"}]
        assert client.post(native, json=body).status_code in (400, 422)
        body["items"] = [{"kind": "mist", "graph": {"version": 1, "layers": [{"id": "surface", "name": "x", "visible": True, "nodes": []}]}}]
        assert client.post(native, json=body).status_code in (400, 422)
        body["items"] = [{"kind": item["kind"], "graph": {**deepcopy(item["graph"]), "layers": []}}]
        assert client.post(native, json=body).status_code in (400, 422)  # a design without layers is refused
