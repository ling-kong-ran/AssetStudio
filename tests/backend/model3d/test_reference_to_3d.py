"""Jobs that model from one concept picture."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from image_channel import channel
from PIL import Image, ImageDraw
from test_local_reconstruction import _asymmetric_sheet

from core_daemon import concept_views, local_reconstruction, reference_jobs
from core_daemon import store as store_mod
from core_daemon.store import Problem, Store

SURFACE = {"metallic": 0.1, "roughness": 0.75}


def test_a_concept_job_cut_off_by_a_restart_is_marked_failed(tmp_path: Path):
    store = Store(tmp_path / "store")
    jid = "r3d_0123456789ab"
    reference_jobs._write(store, {"id": jid, "name": "x", "stage": "preparing", "createdAt": 1.0})
    job = reference_jobs.get_job(store, jid)  # no thread in this process owns it any more
    assert job["stage"] == "failed" and "重启" in job["error"]


def _concept_image(path: Path):
    im = Image.new("RGBA", (240, 240))
    art = ImageDraw.Draw(im)
    art.rounded_rectangle((43, 35, 198, 212), 16, fill=(32, 93, 170, 255))
    art.rounded_rectangle((76, 58, 158, 136), 10, fill=(140, 182, 61, 255))
    im.save(path)
    return path


def _wait_for_stage(store, job_id, stage):
    end = time.monotonic() + 90
    while time.monotonic() < end:
        job = reference_jobs.get_job(store, job_id)
        assert job["stage"] != "failed", job.get("error")
        if job["stage"] == stage:
            return job
        time.sleep(0.08)
    pytest.fail(f"Timed out waiting for {stage}")


def test_interrupted_concept_approval_preserves_the_review_and_edited_views(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "store")
    jid = "r3d_2123456789ab"
    job = {"id": jid, "name": "test", "stage": "generating", "params": {},
           "viewPaths": {"back": "edited.png"}, "editedViews": ["back"], "approvedAt": 1}
    reference_jobs._write(store, job)
    recovered = reference_jobs.get_job(store, jid)
    assert recovered["stage"] == "review" and recovered["approvedAt"] is None
    assert recovered["conceptWarnings"] and recovered["viewPaths"] == job["viewPaths"]

    def rebuild(store, **kwargs):
        assert kwargs["edited_views"] == ["back"]
        return {"asset": {"id": "local"}, "path": str(tmp_path / "final.glb"), "stats": {}}

    monkeypatch.setattr(local_reconstruction, "reconstruct", rebuild)
    assert reference_jobs.approve_concept(store, jid)["stage"] == "completed"


def test_a_concept_waits_for_the_review_and_is_only_built_after_it(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "store")
    channel(monkeypatch, [_asymmetric_sheet(tmp_path / "drawn.png")])
    original = _concept_image(tmp_path / "concept.png")
    review = reference_jobs.start_concept(store, source_path=original, name="本机预览", target_length=1.25, material_plan=SURFACE)
    # A new reader sees the same review and won't mark the paused stage as interrupted.
    assert review["stage"] == "review" and reference_jobs.get_job(Store(store.root), review["id"])["stage"] == "review"
    assert "assetId" not in review and not list(store.objects.glob("*.glb"))
    assert set(review["viewPaths"]) == {"front", "right", "top"} and all(Path(p).is_file() for p in review["viewPaths"].values())
    with pytest.raises(Problem) as unknown:
        reference_jobs.approve_concept(store, review["id"], {"back": original})
    assert unknown.value.status == 422 and reference_jobs.get_job(store, review["id"])["stage"] == "review"
    done = reference_jobs.approve_concept(store, review["id"], {"front": original})
    assert done["stage"] == "completed", done.get("error")
    assert done["editedViews"] == ["front"] and done["audit"]["heldOut"] is None and done["params"]["targetLength"] == 1.25
    assert done["referencePath"] != review["referencePath"] and done["viewPaths"]["right"] == review["viewPaths"]["right"]
    assert Path(done["path"]) == store.asset_path(done["assetId"]) and store.asset_path(done["assetId"]).read_bytes()[:4] == b"glTF"
    with pytest.raises(Problem) as twice:
        reference_jobs.approve_concept(store, review["id"])
    assert twice.value.status == 409


@pytest.mark.parametrize("edit", [None, "back"])
def test_six_view_concept_builds_from_the_reviewed_views(tmp_path: Path, monkeypatch, edit):
    store = Store(tmp_path / "store")
    source = _concept_image(tmp_path / "concept.png")
    resume = threading.Event()
    received = []

    def prepare(store, path, out, job, save, **options):
        assert options["target_length"] == 2.5
        assert resume.wait(10)
        assert path.is_file() and path.parent == out and not source.exists()
        views = {key: str(_concept_image(out / f"{key}.png")) for key in reference_jobs.CONCEPT_VIEWS}
        sheet = out / "sheet.png"
        concept_views.make_sheet(path, views, sheet)
        return {"views": views, "sheetPath": str(sheet), "warnings": ["预览"],
                "parts": [{"id": "p01"}]}

    def build(store, **kwargs):
        received.append(kwargs)
        return {"asset": {"id": "local"}, "path": str(tmp_path / "final.glb"),
                "stats": {"triangles": 8}, "parts": [{"id": "p02"}]}

    channel(monkeypatch, [])
    monkeypatch.setattr(concept_views, "prepare_concept", prepare)
    monkeypatch.setattr(local_reconstruction, "reconstruct", build)
    queued = reference_jobs.start_concept(store, source_path=source, target_length=2.5, material_plan=SURFACE, run_async=True)
    source.unlink()
    try:
        assert reference_jobs.get_job(Store(store.root), queued["id"])["stage"] == "preparing"
        with pytest.raises(Problem) as busy:
            reference_jobs.rerun_concept(store, queued["id"])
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
    assert received[0].get("edited_views") == ([edit] if edit else None)


def test_store_sees_the_desktop_worker_only_while_it_polls(tmp_path: Path, monkeypatch):
    # The clock of the store is the test's, so a slow machine sees the same worker as a fast one.
    clock = SimpleNamespace(now=1_000_000.0)
    monkeypatch.setattr(store_mod, "time", SimpleNamespace(time=lambda: clock.now))
    st = Store(tmp_path / "s")
    assert st.provider_worker()["online"] is False
    assert st.claim("desk", consumer="workspace") is None
    assert st.provider_worker()["online"] is False  # the editor tab is not the desktop worker
    st.claim("desk", consumer="provider")
    clock.now += store_mod.PROVIDER_SEEN_WINDOW_S - 0.5
    assert st.provider_worker()["online"] is True
    clock.now += 1
    assert st.provider_worker()["online"] is False
    # while it carries out a command it stops polling but holds a live lease
    st.submit("c1", {"type": "provider.browser", "provider": "tripo", "action": "look"}, provider=True)
    assert st.claim("desk", consumer="provider")["id"] == "c1"
    clock.now += store_mod.PROVIDER_SEEN_WINDOW_S + 1
    worker = st.provider_worker()
    assert worker["online"] is True and worker["busy"] is True and worker["lastSeenS"] == store_mod.PROVIDER_SEEN_WINDOW_S + 1
    clock.now += store_mod.LEASE_SECONDS
    assert st.provider_worker()["online"] is False  # the lease ran out
