from contextlib import closing
import json
from pathlib import Path
import struct
import time

from core_daemon import publish as publish_mod

from core_daemon.presets import licence_mark
from core_daemon.store import Store


def _minimal_glb(tag: str = "a") -> bytes:
    payload = json.dumps({"asset": {"version": "2.0", "generator": tag}}).encode("utf-8")
    pad = (-len(payload)) % 4
    raw = payload + b" " * pad
    return struct.pack("<4sII", b"glTF", 2, 20 + len(raw)) + struct.pack("<I4s", len(raw), b"JSON") + raw


def test_delete_assets_removes_json_keyed_and_bare_publications(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "store")
    a = store.import_bytes(_minimal_glb("a"), "alpha.glb")
    b = store.import_bytes(_minimal_glb("b"), "beta.glb")

    proj = tmp_path / "godot_proj"
    proj.mkdir()

    seen_licences: list[tuple[str, str | None, str | None]] = []

    def _fake_export(
        source: Path,
        project: Path,
        _tmp: Path,
        ident: str,
        _folder: str,
        _external: bool,
        *,
        store: Store,
        operation: dict | None = None,
        licence: str,
        licence_until: str | None,
        account_code: str | None,
    ):
        # A model of the user's own carries no account code: that mark is for content from the paid library.
        assert account_code is None
        seen_licences.append((licence, licence_until, licence_mark.read_glb_licence(source)))
        out = project / f"{ident}.tscn"
        out.write_text("ok", encoding="utf-8")
        return out, {"mode": "fake"}, []

    monkeypatch.setattr(publish_mod, "export_godot", _fake_export)
    monkeypatch.setattr(publish_mod, "editor_path", lambda kind, store: kind)
    publish_mod.publish(store, a["id"], "godot", str(proj), open_engine=False)
    publish_mod.publish(store, b["id"], "godot", str(proj), open_engine=False)
    assert seen_licences == [
        ("commercial", "perpetual", "commercial"),
        ("commercial", "perpetual", "commercial"),
    ]

    # Also verify a legacy bare-ID publication row is removed while a 2-element active lock stays untouched.
    lock_key = json.dumps([str(proj.resolve()), "godot"])
    with store.write() as db:
        db.execute("INSERT OR REPLACE INTO publications VALUES(?,NULL,?,?)", (a["id"], time.time(), "{}"))
        db.execute("INSERT OR REPLACE INTO publications VALUES(?,?,?,NULL)", (lock_key, "owner-1", time.time()))
        before = [r["asset_id"] for r in db.execute("SELECT asset_id FROM publications").fetchall()]
    assert len(before) == 4

    res = store.delete_assets([a["id"]])
    assert res["deleted"] == [a["id"]]

    with closing(store.connect()) as db:
        remaining = {r["asset_id"] for r in db.execute("SELECT asset_id FROM publications").fetchall()}

    expected_b_key = json.dumps([str(proj.resolve()), "godot", b["id"]])
    assert remaining == {expected_b_key, lock_key}
