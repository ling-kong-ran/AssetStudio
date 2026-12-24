from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from core_daemon import agent_skills, skill_packages, skill_store
from core_daemon.presets import store as preset_store
from core_daemon.store import Store

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "sync_published_skills_for_build.py"
_SPEC = importlib.util.spec_from_file_location("sync_published_skills_for_build", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
syncer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(syncer)


def _gen_keypair():
    priv = Ed25519PrivateKey.generate()
    raw_priv = priv.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    raw_pub = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    kid = "sk_testkey1234567"
    return kid, raw_priv, raw_pub, base64.b64encode(raw_pub).decode("ascii")


def _sample_files(tag: str) -> dict[str, str]:
    return {
        "SKILL.md": f"---\nname: assetstudio-vfx\ndescription: {tag}\n---\n# VFX ({tag})\n\nCall vfx(action=\"list\").\n",
        "design.md": f"# Design ({tag})\n\nThe workflow hands this chapter to its step.\n",
        "extra.md": f"# Extra ({tag})\n\nUse studio_info(action=\"status\").\n",
    }


def test_a_published_skill_without_a_chapter_the_workflows_need_stops_the_build(tmp_path: Path) -> None:
    kid, priv, _pub, pub_b64 = _gen_keypair()
    cfg_path = tmp_path / "cloud_public_key.json"
    cfg_path.write_text(
        json.dumps({"cloudUrl": "https://cloud.example.test", "skillKeys": [{"kid": kid, "publicKey": pub_b64}]}), encoding="utf-8")
    files = _sample_files("v2")
    del files["design.md"]
    manifest = skill_packages.build_manifest(skill="assetstudio-vfx", version=2, files=files, min_app_version="0.1.0",
                                             max_app_version="9.9.9", published_at=1700000000)
    package = {"ok": True, "package": skill_packages.sign_manifest(manifest, kid=kid, private_key_bytes=priv), "files": files}
    index = {"ok": True, "skills": [{"skill": "assetstudio-vfx", "version": 2, "rolloutPct": 100}]}
    with pytest.raises(skill_packages.PackageError, match="lacks design"):
        syncer.sync_published_skills(config_path=cfg_path, out_dir=tmp_path / "published", app_version="0.2.0",
                                     fetcher=lambda url: index if "/cloud/skills/index" in url else package,
                                     valid_actions={"vfx": frozenset({"list"}), "studio_info": frozenset({"status"})})
    assert not (tmp_path / "published").exists(), "nothing of it gets into the installer"


def test_sync_published_skills_verifies_signature_and_skips_partial_rollout(tmp_path: Path) -> None:
    kid, priv, _pub, pub_b64 = _gen_keypair()
    cfg_path = tmp_path / "cloud_public_key.json"
    cfg_path.write_text(
        json.dumps({"cloudUrl": "https://cloud.example.test", "skillKeys": [{"kid": kid, "publicKey": pub_b64}]}),
        encoding="utf-8",
    )

    files_v2 = _sample_files("verified-v2")
    m2 = skill_packages.build_manifest(
        skill="assetstudio-vfx",
        version=2,
        files=files_v2,
        min_app_version="0.1.0",
        max_app_version="9.9.9",
        published_at=1700000000,
    )
    env2 = skill_packages.sign_manifest(m2, kid=kid, private_key_bytes=priv)

    def fake_fetch(url: str):
        if "/cloud/skills/index" in url:
            return {
                "ok": True,
                "skills": [
                    {"skill": "assetstudio-vfx", "version": 2, "rolloutPct": 100},
                    {"skill": "assetstudio-sfx", "version": 2, "rolloutPct": 25},
                    {"skill": "of-a-newer-app", "version": 2, "rolloutPct": 100},
                ],
            }
        if url.endswith("/cloud/skills/packages/assetstudio-vfx/2"):
            return {"ok": True, "package": env2, "files": files_v2}
        raise AssertionError(f"Unexpected fetch URL: {url}")

    out_dir = tmp_path / "published"
    res = syncer.sync_published_skills(
        config_path=cfg_path,
        out_dir=out_dir,
        app_version="0.2.0",
        fetcher=fake_fetch,
        valid_actions={"vfx": frozenset({"list"}), "studio_info": frozenset({"status"})},
    )
    assert res["synced"] == {"assetstudio-vfx": 2}
    assert res["notShipped"] == ["of-a-newer-app"]
    # The folder is laid out like the one it replaces: the published chapters, and our own meta.json with their version.
    assert [p.name for p in out_dir.iterdir()] == ["assetstudio-vfx"]
    packed = out_dir / "assetstudio-vfx"
    assert {p.name: p.read_text(encoding="utf-8") for p in packed.glob("*.md")} == files_v2
    ours = json.loads((agent_skills.skills_root() / "assetstudio-vfx" / "meta.json").read_text(encoding="utf-8"))
    assert json.loads((packed / "meta.json").read_text(encoding="utf-8")) == {**ours, "meta": {**ours["meta"], "version": 2}}


def test_sync_published_skills_rejects_tampered_package(tmp_path: Path) -> None:
    kid, priv, _pub, pub_b64 = _gen_keypair()
    cfg_path = tmp_path / "cloud_public_key.json"
    cfg_path.write_text(
        json.dumps({"cloudUrl": "https://cloud.example.test", "skillKeys": [{"kid": kid, "publicKey": pub_b64}]}),
        encoding="utf-8",
    )

    files_v2 = _sample_files("signed")
    m2 = skill_packages.build_manifest(
        skill="assetstudio-vfx",
        version=2,
        files=files_v2,
        min_app_version="0.1.0",
        max_app_version="9.9.9",
        published_at=1700000000,
    )
    env2 = skill_packages.sign_manifest(m2, kid=kid, private_key_bytes=priv)
    tampered = dict(files_v2)
    tampered["SKILL.md"] = tampered["SKILL.md"] + "\n# tampered\n"

    def fake_fetch(url: str):
        if "/cloud/skills/index" in url:
            return {"ok": True, "skills": [{"skill": "assetstudio-vfx", "version": 2, "rolloutPct": 100}]}
        return {"ok": True, "package": env2, "files": tampered}

    with pytest.raises(skill_packages.PackageError):
        syncer.sync_published_skills(
            config_path=cfg_path,
            out_dir=tmp_path / "published",
            app_version="0.2.0",
            fetcher=fake_fetch,
            valid_actions={"vfx": frozenset({"list"}), "studio_info": frozenset({"status"})},
        )


def test_the_version_a_build_packed_is_respected_by_skill_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preset_store, "BUNDLED", tmp_path / "shipped")
    vfx_dir = agent_skills.skills_root() / "assetstudio-vfx"
    vfx_dir.mkdir(parents=True)
    (vfx_dir / "SKILL.md").write_bytes(_sample_files("baked-v2")["SKILL.md"].encode("utf-8"))
    (vfx_dir / "meta.json").write_text(
        json.dumps({"slug": "assetstudio-vfx", "family": "skill", "tier": "free", "i18n": {}, "meta": {"version": 2}}),
        encoding="utf-8")

    store = Store(tmp_path / "data")
    # Bundled baseline now reports version 2 (not 1).
    layer = agent_skills.read_skill_layered("assetstudio-vfx", store=store, current_app_version="0.2.0")
    assert layer["version"] == 2
    assert layer["source"] == "bundled"

    # Installing v3 still upgrades cleanly above bundled v2.
    kid, priv, pub, _ = _gen_keypair()
    files_v3 = _sample_files("ota-v3")
    m3 = skill_packages.build_manifest(
        skill="assetstudio-vfx",
        version=3,
        files=files_v3,
        min_app_version="0.1.0",
        max_app_version="9.9.9",
        published_at=1700000100,
    )
    env3 = skill_packages.sign_manifest(m3, kid=kid, private_key_bytes=priv)
    skill_store.install_verified_package(
        store,
        env3,
        files_v3,
        public_keys={kid: pub},
        current_app_version="0.2.0",
        valid_actions={"vfx": frozenset({"list"}), "studio_info": frozenset({"status"})},
    )
    layer3 = agent_skills.read_skill_layered("assetstudio-vfx", store=store, current_app_version="0.2.0")
    assert layer3["version"] == 3
    assert layer3["source"] == "updated"
