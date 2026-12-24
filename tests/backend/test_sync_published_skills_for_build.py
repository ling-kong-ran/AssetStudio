"""The build ships only published skills whose signature checks out, and the installed app upgrades from those."""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
from urllib.error import URLError

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from core_daemon import agent_skills, skill_packages, skill_store
from core_daemon.presets import store as preset_store
from core_daemon.store import Store

ACTIONS = {"vfx": frozenset({"list"}), "studio_info": frozenset({"status"})}
KID = "sk_testkey1234567"
KEY = Ed25519PrivateKey.generate()
PUBLIC = KEY.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


syncer = _script("sync_published_skills_for_build")


def _package(version: int, without: str = "") -> tuple[dict, dict[str, str]]:
    """A signed package of the effects skill and its files."""
    files = {
        "SKILL.md": f"---\nname: assetstudio-vfx\ndescription: v{version}\n---\n# VFX (v{version})\n\nCall vfx(action=\"list\").\n",
        "design.md": f"# Design (v{version})\n\nThe workflow hands this chapter to its step.\n",
        "extra.md": f"# Extra (v{version})\n\nUse studio_info(action=\"status\").\n",
    }
    files.pop(without, None)
    manifest = skill_packages.build_manifest(skill="assetstudio-vfx", version=version, files=files, min_app_version="0.1.0",
                                             max_app_version="9.9.9", published_at=1700000000 + version)
    private = KEY.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    return skill_packages.sign_manifest(manifest, kid=KID, private_key_bytes=private), files


def _sync(tmp_path: Path, package: dict, files: dict[str, str]) -> dict:
    config = tmp_path / "cloud_public_key.json"
    config.write_text(json.dumps({"cloudUrl": "https://cloud.example.test",
                                  "skillKeys": [{"kid": KID, "publicKey": base64.b64encode(PUBLIC).decode("ascii")}]}), encoding="utf-8")

    def fetch(url: str) -> dict:
        if "/cloud/skills/index" in url:
            return {"ok": True, "skills": [{"skill": "assetstudio-vfx", "version": 2, "rolloutPct": 100},
                                           {"skill": "assetstudio-sfx", "version": 2, "rolloutPct": 25},
                                           {"skill": "of-a-newer-app", "version": 2, "rolloutPct": 100}]}
        assert url.endswith("/cloud/skills/packages/assetstudio-vfx/2"), url
        return {"ok": True, "package": package, "files": files}

    return syncer.sync_published_skills(config_path=config, out_dir=tmp_path / "published", app_version="0.2.0", fetcher=fetch, valid_actions=ACTIONS)


def test_sync_published_skills_verifies_signature_and_skips_partial_rollout(tmp_path: Path) -> None:
    package, files = _package(2)
    done = _sync(tmp_path, package, files)
    assert done["synced"] == {"assetstudio-vfx": 2} and done["notShipped"] == ["of-a-newer-app"]
    # The folder is laid out like the one it replaces: the published chapters, and our own meta.json with their version.
    assert [p.name for p in (tmp_path / "published").iterdir()] == ["assetstudio-vfx"]
    packed = tmp_path / "published" / "assetstudio-vfx"
    assert {p.name: p.read_text(encoding="utf-8") for p in packed.glob("*.md")} == files
    ours = json.loads((agent_skills.skills_root() / "assetstudio-vfx" / "meta.json").read_text(encoding="utf-8"))
    assert json.loads((packed / "meta.json").read_text(encoding="utf-8")) == {**ours, "meta": {**ours["meta"], "version": 2}}


def test_sync_published_skills_rejects_tampered_package(tmp_path: Path) -> None:
    package, files = _package(2)
    with pytest.raises(skill_packages.PackageError):
        _sync(tmp_path, package, {**files, "SKILL.md": files["SKILL.md"] + "\n# tampered\n"})


def test_a_published_skill_without_a_chapter_the_workflows_need_stops_the_build(tmp_path: Path) -> None:
    with pytest.raises(skill_packages.PackageError, match="lacks design"):
        _sync(tmp_path, *_package(2, without="design.md"))
    assert not (tmp_path / "published").exists(), "nothing of it gets into the installer"


def test_only_a_missing_network_lets_the_build_go_on_without_them(tmp_path: Path, monkeypatch) -> None:
    def run(error: Exception) -> int:
        def fail(*_a, **_k):
            raise error

        monkeypatch.setattr(syncer, "sync_published_skills", fail)
        return syncer.main(["--config", str(tmp_path / "c.json"), "--out", str(tmp_path / "out")])

    assert run(URLError("offline")) == 0
    with pytest.raises(ValueError, match="bad cfg"):
        run(ValueError("bad cfg"))

    writer = _script("write_cloud_client_config")

    def unreachable(*_a, **_k):
        raise URLError("unreachable")

    monkeypatch.setattr(writer, "urlopen", unreachable)
    with pytest.raises(URLError):
        writer.fetch_skill_keys("https://cloud.example.test")


def test_the_version_a_build_packed_is_respected_by_skill_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preset_store, "BUNDLED", tmp_path / "shipped")
    packed = agent_skills.skills_root() / "assetstudio-vfx"
    packed.mkdir(parents=True)
    (packed / "SKILL.md").write_bytes(_package(2)[1]["SKILL.md"].encode("utf-8"))
    (packed / "meta.json").write_text(
        json.dumps({"slug": "assetstudio-vfx", "family": "skill", "tier": "free", "i18n": {}, "meta": {"version": 2}}), encoding="utf-8")
    store = Store(tmp_path / "data")

    def used() -> tuple[int, str]:
        layer = agent_skills.read_skill_layered("assetstudio-vfx", store=store, current_app_version="0.2.0")
        return layer["version"], layer["source"]

    assert used() == (2, "bundled")
    skill_store.install_verified_package(store, *_package(3), public_keys={KID: PUBLIC}, current_app_version="0.2.0", valid_actions=ACTIONS)
    assert used() == (3, "updated")
