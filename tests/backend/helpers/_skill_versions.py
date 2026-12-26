"""A published version of a skill, signed and installed as the update check does it."""
from __future__ import annotations

from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from core_daemon import skill_packages, skill_store
from core_daemon.store import Store


def install_version(store: Store, skill: str, version: int, files: dict[str, str]) -> Path:
    """Install `files` as `version` of `skill`; returns the folder it lies in."""
    key = Ed25519PrivateKey.generate()
    raw = key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    manifest = skill_packages.build_manifest(skill=skill, version=version, files=files, min_app_version="0.1.0",
                                             max_app_version="9.0.0", published_at=1700000000 + version)
    envelope = skill_packages.sign_manifest(manifest, kid="sk_test", private_key_bytes=raw)
    skill_store.install_verified_package(store, envelope, files, public_keys={"sk_test": public})
    return skill_store.official_root(store) / str(version) / skill
