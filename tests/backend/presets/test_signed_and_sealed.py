"""The check of signatures shared by skill updates and paid workflows, and reading single files out of an encrypted payload."""

from __future__ import annotations

import base64
import io
import os
import tracemalloc
import zipfile

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from core_daemon import signed, skill_packages
from core_daemon.presets import crypto

DOMAIN = b"some-content-v1\n"


class Key:
    def __init__(self, kid: str):
        key = Ed25519PrivateKey.generate()
        self.kid, self.private = kid, key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        self.public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.row = {"kid": kid, "publicKey": base64.b64encode(self.public).decode()}

    def sign(self, **more):
        return signed.sign({"purpose": "some", "v": 1, "what": "äß", **more}, purpose="some", domain=DOMAIN, kid=self.kid, private_key=self.private)


def test_a_signed_payload_is_given_back():
    one, spare = Key("one"), Key("spare")
    keys = signed.public_keys([one.row, spare.row])
    for key in (one, spare):
        assert signed.verified(key.sign(), keys, purpose="some", domain=DOMAIN)["what"] == "äß"


def test_an_envelope_that_was_changed_is_refused(subtests):
    for change, code in [
        (lambda e: None, "INVALID_FORMAT"),
        (lambda e: {**e, "v": 2}, "WRONG_PURPOSE"),
        (lambda e: {**e, "purpose": "other"}, "WRONG_PURPOSE"),
        (lambda e: {**e, "kid": "nobody"}, "UNKNOWN_KEY"),
        (lambda e: {**e, "kid": ["one"]}, "INVALID_FORMAT"),
        (lambda e: {**e, "payload": e["payload"].replace("äß", "ab")}, "BAD_SIGNATURE"),
        (lambda e: {**e, "sig": "!!"}, "BAD_SIGNATURE"),
        (lambda e: {**e, "sig": "é"}, "BAD_SIGNATURE"),
    ]:
        with subtests.test(code=code, change=change.__code__.co_firstlineno):
            one = Key("one")
            with pytest.raises(signed.PackageError) as refused:
                signed.verified(change(one.sign()), {"one": one.public}, purpose="some", domain=DOMAIN)
            assert refused.value.code == code


def test_a_signature_for_one_purpose_is_none_for_another():
    """The same key and payload, and an outer purpose that was exchanged."""
    one = Key("one")
    with pytest.raises(signed.PackageError) as refused:
        signed.verified({**one.sign(), "purpose": "other"}, {"one": one.public}, purpose="other", domain=b"other-content-v1\n")
    assert refused.value.code == "BAD_SIGNATURE"
    with pytest.raises(signed.PackageError) as refused:
        signed.verified({**one.sign(), "purpose": "other"}, {"one": one.public}, purpose="other", domain=DOMAIN)
    assert refused.value.code == "INVALID_MANIFEST"


def test_a_list_of_keys_with_one_wrong_row_is_refused(subtests):
    for rows, said in [
        ({"kid": "a"}, "list"), (["a"], "needs a kid"), ([{"kid": "a"}], "needs a kid"), ([{"kid": "a", "publicKey": "*"}], "'a' is not base64"),
        ([{"kid": "a", "publicKey": "AAAA"}], "'a' has not the length"),
        ([{"kid": "a", "publicKey": base64.b64encode(bytes([n]) * 32).decode()} for n in (1, 2)], "two different keys are called 'a'"),
    ]:
        with subtests.test(said=said):
            with pytest.raises(ValueError, match=said):
                signed.public_keys(rows)


# ---------------------------------------------------------------- out of an encrypted payload

CHUNK = 4096


def sealed(plain: bytes, chunk: int = CHUNK) -> tuple[bytes, bytes]:
    key = os.urandom(32)
    return crypto.encrypt_payload(plain, key, "ver-1", chunk=chunk), key


def test_the_opened_payload_reads_like_the_plain_file(subtests):
    for size in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK, 3 * CHUNK + 17]:
        with subtests.test(size=size):
            plain = os.urandom(size)
            blob, key = sealed(plain)
            assert crypto.decrypt_payload(blob, key, "ver-1") == plain
            with crypto.Opened(io.BytesIO(blob), key, "ver-1") as opened:
                assert (opened.size, opened.seekable(), opened.readable()) == (size, True, True)
                for start in {0, 1, size // 2, max(0, size - 5), size, size + 9, CHUNK - 1, CHUNK, CHUNK + 1}:
                    for length in (0, 1, 7, CHUNK, 5 * CHUNK):
                        opened.seek(start)
                        got = b"".join(iter(lambda: opened.read(min(length, 1000)), b"")) if length else opened.read(0)
                        assert got == (plain[start:] if length else b"")
                opened.seek(-min(size, 3), io.SEEK_END)
                assert opened.read() == plain[size - min(size, 3):]


def test_what_was_changed_moved_or_cut_is_never_handed_out():
    plain = os.urandom(3 * CHUNK)
    blob, key = sealed(plain)
    start, piece = len(blob) - 3 * (CHUNK + 16), CHUNK + 16
    flipped = bytearray(blob)
    flipped[start + piece + 5] ^= 1
    swapped = blob[:start] + blob[start + piece:start + 2 * piece] + blob[start:start + piece] + blob[start + 2 * piece:]
    with crypto.Opened(io.BytesIO(bytes(flipped)), key, "ver-1") as opened:
        assert opened.read(10) == plain[:10]  # the first piece is good
        opened.seek(CHUNK + 100)
        with pytest.raises(crypto.IntegrityError, match="chunk 1"):
            opened.read(1)
    for wrong, own, version in ((swapped, key, "ver-1"), (blob[:-1], key, "ver-1"), (blob[:start + 2 * piece], key, "ver-1"),
                                (blob, os.urandom(32), "ver-1"), (blob, key, "ver-2"), (b"", key, "ver-1")):
        with pytest.raises(crypto.IntegrityError):
            crypto.Opened(io.BytesIO(wrong), own, version)
        with pytest.raises(crypto.IntegrityError):
            crypto.decrypt_payload(wrong, own, version)


def test_one_file_of_a_large_package_is_read_with_little_memory(tmp_path):
    large = os.urandom(24 << 20)
    plain = io.BytesIO()
    with zipfile.ZipFile(plain, "w") as out:
        out.writestr("programs/large.bin", large)
        out.writestr("texts/one.md", "one " * 1000)
    blob, key = sealed(plain.getvalue(), crypto.CHUNK)
    path = tmp_path / "a.blob"
    path.write_bytes(blob)
    del plain, blob
    tracemalloc.start()
    with crypto.Opened(path.open("rb"), key, "ver-1") as opened, zipfile.ZipFile(opened) as package:
        assert package.read("texts/one.md") == b"one " * 1000
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 6 << 20
    with crypto.Opened(path.open("rb"), key, "ver-1") as opened, zipfile.ZipFile(opened) as package:
        assert package.read("programs/large.bin") == large


def test_a_skill_may_have_long_chapters_and_many():
    files = {"SKILL.md": "# Title\n" + "A line.\n" * 1000, **{f"chapter-{n}.md": "# Chapter\n" for n in range(100)}}
    notes = "What is new. " * 100
    manifest = skill_packages.build_manifest(skill="one-skill", version=2, files=files, published_at=1, notes=notes)
    assert set(manifest["files"]) == set(files) and manifest["notes"] == notes.strip()
    large = skill_packages.build_manifest(skill="one-skill", version=2, files={"SKILL.md": "x" * (2 << 20)}, published_at=1)
    assert large["files"]["SKILL.md"]
