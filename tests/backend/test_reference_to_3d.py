"""Tests for 4-view -> 3D jobs (local reconstruction and explicit Tripo web / API), the sheet
splitting and the mirror detection the reference check relies on."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from core_daemon.blueprint_vision import _sheet_split_lines
from core_daemon.fidelity import hull_alignment, load_reference_views

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fidelity import BG, _colorize, _place, _shape, _sheet, _views  # noqa: E402


import pytest


SURFACE = {"metallic": 0.1, "roughness": 0.75}


@pytest.fixture(autouse=True)
def _no_real_tripo(monkeypatch):
    """A developer's TRIPO_API_KEY must never make these tests call the real API (or spend credits)."""
    monkeypatch.delenv("TRIPO_API_KEY", raising=False)


def test_split_follows_the_gutter_when_a_view_crosses_the_centre(tmp_path: Path):
    V = _shape()
    views = _views(V)
    qw, qh = 420, 320
    sheet = Image.new("RGB", (qw * 2, qh * 2 + 60), BG)
    sheet.paste(_place(_colorize(views["side"]), 1.6, (qw, qh)), (0, 0))
    top = _place(_colorize(views["top"]), 2.0, (qw, qh + 40))  # taller panel: its part reaches past the centre line
    sheet.paste(top, (qw, 20))
    sheet.paste(_place(_colorize(views["front"]), 2.6, (qw, qh)), (0, qh + 60))
    sheet.paste(_place(_colorize(views["side"]), 2.2, (qw, qh)), (qw, qh + 60))
    # draw a fan-like disc on the top view that hangs below the exact centre row
    ImageDraw.Draw(sheet).ellipse((qw + 160, qh - 40, qw + 260, qh + 30), fill=(120, 90, 180))
    p = tmp_path / "crossing.png"
    sheet.save(p)
    rs, _, _ = _sheet_split_lines(sheet)
    arr = np.asarray(sheet, dtype=np.int16)
    art_rows = np.nonzero((np.abs(arr - np.array(BG)).max(axis=2) > 24).any(axis=1))[0]
    disc_bottom = qh + 30
    bottom_art_top = int(art_rows[art_rows > disc_bottom + 1].min())
    assert disc_bottom < rs < bottom_art_top  # in the blank gutter, below the part that crosses the centre
    side_mask = load_reference_views(p)["side"][1]
    ys, _ = np.nonzero(side_mask)
    # the side panel holds only the side view: no fragment of the disc at its top edge
    assert ys.min() > 20


def test_mirror_is_detected_only_when_clearly_better():
    # Wide-and-tall at the rear, narrow-and-low at the front: a top view drawn nose-the-other-way
    # cannot be reconciled with the side and front views, so the mirror is detectable.
    V = np.zeros((128, 72, 64), dtype=bool)
    V[8:80, 28:44, 4:24] = True      # low narrow nose section
    V[80:120, 6:66, 4:60] = True     # tall wide rear block
    views = _views(V)
    masks = {k: views[k] for k in ("top", "side", "front")}
    assert tuple(hull_alignment(masks)["flip"]) == (False, False)
    mirrored = dict(masks, top=masks["top"][:, ::-1])
    assert hull_alignment(mirrored)["flip"][0] is True
    # The test vehicle from test_fidelity fits either way: keep the drawing as it is
    sym = {k: v for k, v in _views(_shape()).items() if k in ("top", "side", "front")}
    assert tuple(hull_alignment(dict(sym, top=sym["top"][:, ::-1]))["flip"]) == (False, False)


def _fake_model_3d(tmp: Path):
    """Stand-in for the MCP calls (no Blender): returns results that point at real image files."""
    img = tmp / "fake_render.png"
    Image.new("RGB", (64, 48), (90, 80, 160)).save(img)
    calls: list[str] = []

    def call(store, action, params):
        calls.append(action)
        assert Path(params["ref_image_path"]).is_file()
        if action == "reference_check":
            return {"ok": True, "data": {"verdict": "consistent", "geometryCeiling": 98.2, "summary": "ok",
                                         "worstView": "front", "sheetPath": str(img),
                                         "perView": {"top": {"ceilingScore": 99.0, "unsupportedPct": 0.4}}}}
        fid = {"geometryScore": 95.7, "appearanceScore": 64.4, "structureScore": 99.5, "overallScore": 89.8,
               "geometryCeiling": 98.2, "sheetPath": str(img),
               "perView": {"top": {"geometry": {"score": 97.0, "iou": 98.5, "boundaryF": 99.4},
                                   "appearance": {"score": 71.5}, "structure": {"score": 99.5}}}}
        return {"ok": True, "data": {"fidelity": fid, "stages": {"base": {"geometryScore": 95.6}},
                                     "captures": {"top": str(img), "iso": str(img)}, "summary": "done",
                                     "baseImport": {"triangles": 160000, "meshCount": 3}, "sessionId": params["session_id"]}}

    return call, calls


def test_reference3d_job_routes(tmp_path: Path, monkeypatch):
    import base64
    import io

    from fastapi.testclient import TestClient

    from core_daemon import api, reference_jobs
    from core_daemon.store import Store

    class _InlineThread:  # run the background job inside the request: no timing window to race
        def __init__(self, target, args=(), **_kw):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

    store = Store(tmp_path / "store")
    fake, calls = _fake_model_3d(tmp_path)
    monkeypatch.setattr(reference_jobs, "_call_model_3d", fake)
    # Swap the thread only inside reference_jobs: patching threading.Thread itself would also run the
    # workflow runtime's queue workers inline when create_app builds it, and the test would never return.
    monkeypatch.setattr(reference_jobs, "threading", SimpleNamespace(Thread=_InlineThread))
    glb = tmp_path / "base.glb"
    glb.write_bytes(b"glTF")
    _tripo_ready(monkeypatch, reference_jobs)
    monkeypatch.setattr(reference_jobs, "_generate_tripo", lambda st, job, ref, jd: str(glb))
    client = TestClient(api.create_app(store, "test-token"))
    hdr = {"Authorization": "Bearer test-token"}

    buf = io.BytesIO()
    Image.open(_sheet(_views(_shape()), tmp_path / "ref.png")).save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    bad = client.post("/production/reference3d/start", json={"imageBase64": "A" * 80}, headers=hdr)
    assert bad.status_code == 422

    r = client.post("/production/reference3d/start", json={"imageBase64": b64, "name": "测试飞艇", "method": "tripo"}, headers=hdr)
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    job = client.get(f"/production/reference3d/jobs/{jid}", headers=hdr).json()["job"]
    assert job["stage"] == "completed", job.get("error")
    assert calls == ["reference_check", "reference_to_3d"]
    assert job["name"] == "测试飞艇" and job["method"] == "tripo" and job["base"]["triangles"] == 160000
    assert job["referenceCheck"]["verdict"] == "consistent" and job["referenceCheck"]["sheetUrl"]
    assert job["scores"]["geometryScore"] == 95.7 and job["perView"]["top"]["iou"] == 98.5
    assert set(job["renderUrls"]) == {"top", "iso"}
    for url in (job["referenceUrl"], job["fidelitySheetUrl"], job["renderUrls"]["iso"]):
        m = client.get(url, headers=hdr)
        assert m.status_code == 200 and m.headers["content-type"] == "image/png"
    assert client.get(f"/production/reference3d/media/{jid}/..%2Fjob.json", headers=hdr).status_code in (400, 404)
    assert client.get("/production/reference3d/jobs/not-a-job", headers=hdr).status_code == 400

    assert [j["id"] for j in client.get("/production/reference3d/jobs", headers=hdr).json()["jobs"]] == [jid]
    assert client.delete(f"/production/reference3d/jobs/{jid}", headers=hdr).json()["deleted"] == jid
    assert client.get(f"/production/reference3d/jobs/{jid}", headers=hdr).status_code == 404


def test_reference3d_job_records_failures(tmp_path: Path, monkeypatch):
    from core_daemon import reference_jobs
    from core_daemon.store import Store

    store = Store(tmp_path / "store")
    _tripo_ready(monkeypatch, reference_jobs)
    monkeypatch.setattr(reference_jobs, "_call_model_3d",
                        lambda s, a, p: {"ok": False, "error": {"message": "参考图缺少侧视图"}})
    buf = __import__("io").BytesIO()
    Image.new("RGB", (400, 300), (250, 250, 250)).save(buf, format="PNG")
    job = reference_jobs.start_job(store, image_base64=__import__("base64").b64encode(buf.getvalue()).decode(),
                                   material_plan=SURFACE, run_async=False)
    assert job["stage"] == "failed" and "侧视图" in job["error"]


def test_reference3d_job_cut_off_by_restart_is_marked_failed(tmp_path: Path):
    from core_daemon import reference_jobs
    from core_daemon.store import Store

    store = Store(tmp_path / "store")
    jid = "r3d_0123456789ab"
    reference_jobs._write(store, {"id": jid, "name": "x", "stage": "building", "createdAt": 1.0, "referenceFile": "reference.png"})
    job = reference_jobs.get_job(store, jid)  # no thread in this process owns it any more
    assert job["stage"] == "failed" and "重启" in job["error"]
    assert reference_jobs.delete_job(store, jid)["deleted"] == jid


def _b64_sheet(tmp_path: Path) -> str:
    import base64
    import io

    buf = io.BytesIO()
    Image.open(_sheet(_views(_shape()), tmp_path / "ref.png")).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _forbid_providers(monkeypatch, reference_jobs):
    def unexpected(*args, **kwargs):
        pytest.fail("A local job must never probe or invoke a remote provider")

    for name in ("capabilities", "_generate_tripo", "_generate_tripo_web"):
        monkeypatch.setattr(reference_jobs, name, unexpected)


def _no_image_model(monkeypatch):
    """Concept preparation asks an image model first. A developer's image channel must not answer."""
    from core_daemon import turnaround_draw
    from core_daemon.store import Problem

    def unavailable(*args, **kwargs):
        raise Problem(422, "No image model could draw the turnaround.")

    monkeypatch.setattr(turnaround_draw, "draw", unavailable)


def test_reference3d_default_route_creates_a_local_asset(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from core_daemon import api, reference_jobs
    from core_daemon.store import Store

    store = Store(tmp_path / "store")
    _forbid_providers(monkeypatch, reference_jobs)
    # Run the real check and reconstruction synchronously on the endpoint's worker thread.
    start = reference_jobs.start_job
    monkeypatch.setattr(reference_jobs, "start_job", lambda *a, **kw: start(*a, **kw, run_async=False))
    headers = {"Authorization": "Bearer test-token"}
    with TestClient(api.create_app(store, "test-token"), headers=headers) as client:
        body = {
            "imageBase64": _b64_sheet(tmp_path),
            "name": "本地样件",
            "targetLength": 1.25,
            "materialPlan": {"metallic": 0.1, "roughness": 0.75},
        }
        r = client.post("/production/reference3d/start", json=body)
        assert r.status_code == 200, r.text
        job = r.json()["job"]
        assert job["stage"] == "completed", job.get("error")
        assert job["method"] == job["params"]["method"] == "local"
        assert job["params"]["targetLength"] == 1.25
        assert "tripo" not in job and "scores" not in job
        assert store.asset_path(job["assetId"]).read_bytes()[:4] == b"glTF"
        assert job["stats"]["triangles"] > 0
        assert set(job["stats"]["perViewIoU"]) == {"front", "right", "top"}
        assert set(job["audit"]["constructionViews"]) == {"front", "right", "top"}
        assert job["audit"]["exact"] is False
        assert client.get(job["referenceCheck"]["sheetUrl"]).status_code == 200
        listed = client.get("/production/reference3d/jobs").json()["jobs"][0]
        assert listed["stats"] == job["stats"] and listed["audit"] == job["audit"]


@pytest.mark.parametrize("method", ["auto", "local"])
def test_local_reconstruction_failure_never_falls_back(tmp_path: Path, monkeypatch, method: str):
    from core_daemon import local_reconstruction, reference_jobs
    from core_daemon.store import Store

    _forbid_providers(monkeypatch, reference_jobs)
    fake, calls = _fake_model_3d(tmp_path)
    monkeypatch.setattr(reference_jobs, "_call_model_3d", fake)

    def fail(store, *, ref_4view_path, name, target_length, resolution, **_kw):
        assert target_length is None and resolution == 96 and Path(ref_4view_path).is_file()
        raise RuntimeError("本地轮廓为空")

    monkeypatch.setattr(local_reconstruction, "reconstruct", fail)
    job = reference_jobs.start_job(Store(tmp_path / "store"), image_base64=_b64_sheet(tmp_path),
                                   method=method, material_plan=SURFACE, run_async=False)
    assert job["stage"] == "failed" and "本地轮廓为空" in job["error"]
    assert job["method"] == "local" and job["params"]["method"] == method
    assert calls == ["reference_check"] and "tripo" not in job


def _concept_image(path: Path):
    im = Image.new("RGBA", (240, 240))
    art = ImageDraw.Draw(im)
    art.rounded_rectangle((43, 35, 198, 212), 16, fill=(32, 93, 170, 255))
    art.rounded_rectangle((76, 58, 158, 136), 10, fill=(140, 182, 61, 255))
    im.save(path)
    return path


def _wait_for_stage(store, job_id, stage):
    import time

    from core_daemon.reference_jobs import get_job

    end = time.monotonic() + 90
    while time.monotonic() < end:
        job = get_job(store, job_id)
        assert job["stage"] != "failed", job.get("error")
        if job["stage"] == stage:
            return job
        time.sleep(0.08)
    pytest.fail(f"Timed out waiting for {stage}")


def test_interrupted_concept_approval_preserves_the_review_and_edited_views(tmp_path: Path, monkeypatch):
    from core_daemon import local_reconstruction, reference_jobs
    from core_daemon.store import Store

    store = Store(tmp_path / "store")
    jid = "r3d_2123456789ab"
    job = {"id": jid, "kind": "concept", "name": "test", "stage": "generating", "params": {},
           "viewPaths": {"back": "edited.png"}, "editedViews": ["back"], "approvedAt": 1,
           "referenceFile": "sheet.png"}
    reference_jobs._write(store, job)
    recovered = reference_jobs.get_job(store, jid)
    assert recovered["stage"] == "review" and recovered["approvedAt"] is None
    assert recovered["conceptWarnings"] and recovered["viewPaths"] == job["viewPaths"]

    def rebuild(store, **kwargs):
        assert kwargs["edited_views"] == ["back"]
        return {"asset": {"id": "local"}, "path": str(tmp_path / "final.glb"), "stats": {}}

    monkeypatch.setattr(local_reconstruction, "reconstruct", rebuild)
    assert reference_jobs.approve_concept(store, jid)["stage"] == "completed"


def test_concept_http_waits_for_review_and_only_builds_after_confirmation(tmp_path: Path, monkeypatch):
    import base64

    from fastapi.testclient import TestClient

    from core_daemon import api, reference_jobs
    from core_daemon.store import Store

    store = Store(tmp_path / "store")
    _forbid_providers(monkeypatch, reference_jobs)
    _no_image_model(monkeypatch)
    original = _concept_image(tmp_path / "concept.png")
    payload = base64.b64encode(original.read_bytes()).decode()
    with TestClient(api.create_app(store, "test-token"), headers={"Authorization": "Bearer test-token"}) as client:
        started = client.post(
            "/production/reference3d/concept",
            json={"imageBase64": payload, "name": "本机预览", "materialPlan": {"metallic": 0.1, "roughness": 0.75}},
        )
        assert started.status_code == 200, started.text
        queued = started.json()["job"]
        assert queued["stage"] == "preparing" and queued["kind"] == "concept"
        job_id = queued["id"]
        _wait_for_stage(store, job_id, "review")
        # A new reader sees the same review and won't mark the paused stage as interrupted.
        assert reference_jobs.get_job(Store(store.root), job_id)["stage"] == "review"
        review = client.get("/production/reference3d/jobs").json()["jobs"][0]
        assert review["stage"] == "review" and review["conceptMethod"] == "silhouette"
        assert "assetId" not in review and not list(store.objects.glob("*.glb"))
        assert set(review["viewUrls"]) == {"front", "right", "top"}
        for url in [review["sourceUrl"], review["referenceUrl"], *review["viewUrls"].values()]:
            assert client.get(url).status_code == 200
        approve = f"/production/reference3d/jobs/{job_id}/approve"
        assert client.post(approve, json={"replacements": {"back": payload}}).status_code == 422
        # HTTP accepts images, never arbitrary file paths sent by the renderer.
        assert client.post(approve, json={"replacements": {"front": str(original)}}).status_code == 422
        assert reference_jobs.get_job(store, job_id)["stage"] == "review"
        accepted = client.post(approve, json={"replacements": {"front": payload}})
        assert accepted.status_code == 200, accepted.text
        assert client.post(approve, json={}).status_code == 409
        done = _wait_for_stage(store, job_id, "completed")
        assert done["editedViews"] == ["front"] and done["audit"]["heldOut"] is None
        assert done["referencePath"] != review["referencePath"] and "scores" not in done
        assert Path(done["path"]) == store.asset_path(done["assetId"])
        assert done["viewPaths"]["right"] == review["viewPaths"]["right"]
        assert client.post(approve, json={}).status_code == 409


@pytest.mark.parametrize("edit", [None, "back"])
def test_six_view_concept_builds_from_the_reviewed_views(tmp_path: Path, monkeypatch, edit):
    import threading

    from core_daemon import concept_views, local_reconstruction, reference_jobs
    from core_daemon.store import Problem, Store

    store = Store(tmp_path / "store")
    _forbid_providers(monkeypatch, reference_jobs)
    source = _concept_image(tmp_path / "concept.png")
    resume = threading.Event()
    received = []

    def prepare(store, path, out, **options):
        assert options["target_length"] == 2.5
        assert resume.wait(10)
        assert path.is_file() and path.parent == out and not source.exists()
        views = {key: str(_concept_image(out / f"{key}.png")) for key in reference_jobs.CONCEPT_VIEWS}
        sheet = out / "sheet.png"
        concept_views.make_sheet(path, views, sheet)
        return {"views": views, "method": "turnaround", "sheetPath": str(sheet), "warnings": ["预览"],
                "parts": [{"id": "p01"}], "draftGlbPath": None}

    def build(store, **kwargs):
        received.append(kwargs)
        return {"asset": {"id": "local"}, "path": str(tmp_path / "final.glb"),
                "stats": {"triangles": 8}, "parts": [{"id": "p02"}]}

    monkeypatch.setattr(concept_views, "prepare_concept", prepare)
    monkeypatch.setattr(local_reconstruction, "reconstruct", build)
    queued = reference_jobs.start_concept(store, source_path=source, target_length=2.5, material_plan=SURFACE, run_async=True)
    source.unlink()
    try:
        assert reference_jobs.list_jobs(Store(store.root))[0]["stage"] == "preparing"
        with pytest.raises(Problem) as busy:
            reference_jobs.delete_job(store, queued["id"])
        assert busy.value.status == 409
    finally:
        resume.set()
    review = _wait_for_stage(store, queued["id"], "review")
    assert not received and review["parts"][0]["id"] == "p01"
    replacements = {edit: _concept_image(tmp_path / "replace.png")} if edit else {}
    done = reference_jobs.approve_concept(Store(store.root), queued["id"], replacements)
    assert done["stage"] == "completed" and done["parts"][0]["id"] == "p02"
    assert len(received) == 1 and received[0]["concept"] is True
    assert len(received[0]["views"]) == 6 and received[0]["target_length"] == 2.5
    assert review["conceptMethod"] == "turnaround" and "draftGlbPath" not in review
    assert received[0].get("edited_views") == ([edit] if edit else None)


# ---------------------------------------------------------------------------
# Tripo as the base model
# ---------------------------------------------------------------------------


def _tripo_ready(monkeypatch, reference_jobs, ready: bool = True, desktop: bool = False):
    monkeypatch.setattr(reference_jobs, "capabilities",
                        lambda store: {"tripo": {"configured": ready, "model": "v3.1-20260211", "baseUrl": "x"},
                                       "tripoWeb": {"desktopOnline": desktop, "busy": False}})


def test_tripo_method_needs_a_key(tmp_path: Path):
    from core_daemon import reference_jobs
    from core_daemon.store import Problem, Store

    with pytest.raises(Problem) as ei:
        reference_jobs.start_job(Store(tmp_path / "s"), image_base64=_b64_sheet(tmp_path), method="tripo", run_async=False)
    assert ei.value.status == 422 and "Tripo API Key" in str(ei.value)


def test_tripo_job_generates_from_the_iso_panel_and_scores_the_other_views(tmp_path: Path, monkeypatch):
    """Real _generate_tripo against the fake Tripo API from test_tripo_client; Blender is faked."""
    import threading
    from http.server import ThreadingHTTPServer

    from test_tripo_client import GLB, _FakeTripo

    from core_daemon import reference_jobs, tripo_client
    from core_daemon.store import Store

    _FakeTripo.state = {}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeTripo)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v3"
    monkeypatch.setattr(tripo_client, "resolve_settings",
                        lambda store: {"configured": True, "apiKey": "tsk_test", "baseUrl": base, "model": "v3.1-20260211"})
    # The client takes its sleep as a default argument, bound when the class was defined.
    monkeypatch.setitem(tripo_client.TripoClient.__init__.__kwdefaults__, "sleep", lambda s: None)
    _tripo_ready(monkeypatch, reference_jobs)
    fake, calls = _fake_model_3d(tmp_path)
    seen: dict = {}

    def call(store, action, params):
        if action == "reference_to_3d":
            seen.update(params)
        return fake(store, action, params)

    monkeypatch.setattr(reference_jobs, "_call_model_3d", call)
    try:
        job = reference_jobs.start_job(Store(tmp_path / "s"), image_base64=_b64_sheet(tmp_path), method="tripo", run_async=False)
    finally:
        srv.shutdown()
    assert job["stage"] == "completed", job.get("error")
    assert job["method"] == job["params"]["method"] == "tripo"
    assert Path(seen["base_glb_path"]).read_bytes() == GLB
    assert seen["base_source"] == "tripo" and seen["construction_views"] == ["iso"]
    assert job["tripo"]["taskId"] == "t1" and job["tripo"]["creditsConsumed"] == 30 and job["tripo"]["status"] == "downloaded"
    pub = reference_jobs.public_job(job)
    assert pub["tripo"]["inputUrl"].endswith("/tripo_input.png")
    assert _FakeTripo.state["upload_ok"] and _FakeTripo.state["upload_name"] == "tripo_input.png"


def test_tripo_failure_is_the_job_result(tmp_path: Path, monkeypatch):
    from core_daemon import reference_jobs
    from core_daemon.store import Problem, Store
    from core_daemon.tripo_client import TripoError

    _tripo_ready(monkeypatch, reference_jobs)

    def broke(store, job, ref, jd):
        job["tripo"] = {"status": "queued", "input": "tripo_input.png"}
        raise TripoError("Insufficient balance", code=2010)

    monkeypatch.setattr(reference_jobs, "_generate_tripo", broke)
    fake, calls = _fake_model_3d(tmp_path)
    monkeypatch.setattr(reference_jobs, "_call_model_3d", fake)
    job = reference_jobs.start_job(Store(tmp_path / "s"), image_base64=_b64_sheet(tmp_path), method="tripo", run_async=False)
    assert job["stage"] == "failed" and "额度不足" in job["error"] and job["tripo"]["status"] == "failed"
    assert calls == ["reference_check"]  # nothing is built without a Tripo model
    # An explicit paid route must fail if its credentials are absent.
    _tripo_ready(monkeypatch, reference_jobs, ready=False)
    with pytest.raises(Problem) as ei:
        reference_jobs.start_job(Store(tmp_path / "s"), image_base64=_b64_sheet(tmp_path), method="tripo", run_async=False)
    assert ei.value.status == 422 and "API Key" in str(ei.value)


def test_iso_input_is_cropped_on_white(tmp_path: Path):
    from core_daemon.reference_jobs import _iso_input

    ref = _sheet(_views(_shape()), tmp_path / "ref.png")
    out = _iso_input(str(ref), tmp_path / "iso.png")
    im = np.asarray(Image.open(out).convert("RGB")).astype(int)
    assert min(im.shape[:2]) >= 512
    corners = np.stack([im[2, 2], im[2, -3], im[-3, 2], im[-3, -3]])
    assert (corners >= 250).all(), corners  # backdrop (and any floor shadow) is white
    fg = (np.abs(im - 255).max(axis=2) > 40)
    assert fg.mean() > 0.2, "the object fills the crop"


def test_method_resolution_never_selects_a_paid_route_automatically():
    from core_daemon.reference_jobs import _resolve_method
    from core_daemon.store import Problem

    def caps(api, web):
        return {"tripo": {"configured": api}, "tripoWeb": {"desktopOnline": web}}

    for api in (True, False):
        for web in (True, False):
            assert _resolve_method(caps(api, web), "auto") == "local"
            assert _resolve_method(caps(api, web), "local") == "local"
    assert _resolve_method(caps(True, True), "tripo") == "tripo"
    assert _resolve_method(caps(True, True), "tripo_web") == "tripo_web"
    for c, m, word in ((caps(True, True), "typo", "未知"), (caps(True, False), "tripo_web", "桌面版"),
                       (caps(False, True), "tripo", "API Key")):
        with pytest.raises(Problem) as ei:
            _resolve_method(c, m)
        assert ei.value.status == 422 and word in str(ei.value)


def test_store_sees_the_desktop_worker_only_while_it_polls(tmp_path: Path, monkeypatch):
    from core_daemon import store as store_mod
    from core_daemon.store import Store

    st = Store(tmp_path / "s")
    assert st.provider_worker()["online"] is False
    assert st.claim("desk", consumer="workspace") is None
    assert st.provider_worker()["online"] is False  # the editor tab is not the desktop worker
    st.claim("desk", consumer="provider")
    assert st.provider_worker()["online"] is True
    monkeypatch.setattr(store_mod, "PROVIDER_SEEN_WINDOW_S", 0.0)
    assert st.provider_worker()["online"] is False
    # while it runs a web generation it stops polling but holds a live lease
    st.submit("c1", {"type": "provider.automate", "provider": "tripo", "prompt": "x"})
    assert st.claim("desk", consumer="provider")["id"] == "c1"
    assert st.provider_worker() == {**st.provider_worker(), "online": True, "busy": True}


def test_tripo_web_job_hands_the_iso_panel_to_the_desktop(tmp_path: Path, monkeypatch):
    """A fake desktop worker claims the provider.automate command the way providerCommands.cjs does."""
    import threading
    import time as _time

    from core_daemon import reference_jobs
    from core_daemon.store import Store

    st = Store(tmp_path / "s")
    _tripo_ready(monkeypatch, reference_jobs, ready=True, desktop=True)
    fake, calls = _fake_model_3d(tmp_path)
    seen: dict = {}
    monkeypatch.setattr(reference_jobs, "_call_model_3d",
                        lambda s_, a, p: (seen.update(p) if a == "reference_to_3d" else None) or fake(s_, a, p))
    got: dict = {}

    def desktop():
        end = _time.monotonic() + 30
        while _time.monotonic() < end:
            job = st.claim("desk", consumer="provider")
            if job:
                got.update(job["command"])
                got["imageOk"] = Path(job["command"]["imagePath"]).is_file()
                st.ack(job["id"], "desk", job["lease"], {"ok": True, "jobId": "w1",
                                                         "asset": {"id": "a_web1", "name": "tripo", "source": "tripo"}})
                return
            _time.sleep(0.05)

    worker = threading.Thread(target=desktop, daemon=True)
    worker.start()
    job = reference_jobs.start_job(st, image_base64=_b64_sheet(tmp_path), method="tripo_web", run_async=False)
    worker.join(5)
    assert job["stage"] == "completed", job.get("error")
    assert job["method"] == "tripo_web"
    assert got["type"] == "provider.automate" and got["provider"] == "tripo" and got["imageOk"]
    assert got["imagePath"].endswith("tripo_input.png") and got["showWindow"] is True
    assert seen["base_asset_id"] == "a_web1" and seen["base_source"] == "tripo_web"
    assert seen["construction_views"] == ["iso"] and "base_glb_path" not in seen
    assert job["tripo"]["status"] == "downloaded" and job["tripo"]["assetId"] == "a_web1"
    assert reference_jobs.public_job(job)["tripo"]["inputUrl"].endswith("/tripo_input.png")


def test_unclaimed_web_job_is_withdrawn(tmp_path: Path, monkeypatch):
    """No desktop picks the command up: it must be withdrawn, or a desktop opened later would still
    spend web credits on it."""
    from core_daemon import reference_jobs
    from core_daemon.store import Store

    st = Store(tmp_path / "s")
    _tripo_ready(monkeypatch, reference_jobs, ready=False, desktop=True)  # looked online, then went away
    monkeypatch.setattr(reference_jobs, "WEB_CLAIM_WAIT_S", 0.3)
    fake, calls = _fake_model_3d(tmp_path)
    monkeypatch.setattr(reference_jobs, "_call_model_3d", fake)
    job = reference_jobs.start_job(st, image_base64=_b64_sheet(tmp_path), method="tripo_web", run_async=False)
    assert job["stage"] == "failed" and "桌面版" in job["error"]
    assert calls == ["reference_check"]
    cmd = st.job(job["tripo"]["commandId"])
    assert cmd["status"] == "failed" and cmd["result"]["code"] == "WITHDRAWN"
    assert st.claim("desk", consumer="provider") is None
