"""Edits refer to the original script, with no access to files in another active session."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from core_daemon.script_revisions import Sources


def _patch(receipt, *edits):
    return {"baseSha256": receipt["sha256"], "edits": list(edits)}


def _edit(line, remove, text):
    return {"line": line, "remove": remove, "text": text}


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r", ""])
def test_edits_use_unchanged_original_lines_and_preserve_unicode_and_final_newlines(tmp_path, ending):
    source = Sources(tmp_path)
    text = "x = 'a\u2028b'\r\n旧 = 2\nx += 3\ry = '😺'" + ending
    receipt = source.record(text)
    assert receipt == {"lines": 4, "finalNewline": bool(ending), "file": receipt["file"],
                       "sha256": hashlib.sha256(text.encode()).hexdigest()}
    assert (tmp_path / receipt["file"]).read_bytes() == text.encode()
    assert source.record(text) == receipt
    result = source.apply(_patch(receipt, _edit(1, 0, "# 内容\n# comment\n"),
                                 _edit(2, 1, "新 = 4\r\n"), _edit(3, 1, "")))
    assert result == "# 内容\n# comment\nx = 'a\u2028b'\r\n新 = 4\r\ny = '😺'" + ending
    assert source.read(receipt["sha256"]) == text
    end = source.apply(_patch(receipt, _edit(4, 1, "# end")))
    assert end.endswith("\r# end")
    if ending:
        assert source.apply(_patch(receipt, _edit(5, 0, "last"))) == text + "last"
    else:
        with pytest.raises(ValueError, match="newline"):
            source.apply(_patch(receipt, _edit(5, 0, "last")))


@pytest.mark.parametrize("edits, error", [
    (None, "edits"), ([], "edits"), ([None], "edits"), ([{"line": 1}], "exactly"),
    ([{**_edit(1, 1, ""), "path": "x"}], "exactly"),
    ([_edit(False, 1, "")], "line"), ([_edit(1, True, "")], "remove"), ([_edit(1, 1, [])], "text"),
    ([_edit(0, 1, "")], "line"), ([_edit(2.5, 1, "")], "line"), ([_edit(5, 1, "")], "line"),
    ([_edit(4, 1, "")], "remove"), ([_edit(1, -1, "")], "remove"), ([_edit(2, 3, "")], "remove"),
    ([_edit(1, 0, "a\n"), _edit(1, 1, "")], "increase"),
    ([_edit(1, 2, "a\n"), _edit(2, 1, "b\n")], "overlapping"),
    ([_edit(3, 1, ""), _edit(1, 1, "")], "increase"),
    ([_edit(1, 1, "x")], "newline"), ([_edit(2, 0, "")], "text"),
    ([_edit(1, 3, "")], "non-empty"), ([_edit(1, 1, "x\n")], "different"),
    ([_edit(1, 1, "\udfff\n")], "UTF-8"),
])
def test_invalid_edit_never_replaces_the_receipt(tmp_path, edits, error):
    source = Sources(tmp_path)
    text = "x\ny\nz\n"
    receipt = source.record(text)
    with pytest.raises(ValueError, match=error):
        source.apply({"baseSha256": receipt["sha256"], "edits": edits})
    assert source.read(receipt["sha256"]) == text


def test_tamper_foreign_receipt_and_unknown_fields_are_refused(tmp_path):
    source = Sources(tmp_path)
    text = "a\nb"
    receipt = source.record(text)
    patch = _patch(receipt, _edit(2, 1, "c"))
    with pytest.raises(ValueError, match="this session"):
        Sources(tmp_path).apply(patch)
    for bad in [None, {}, {**patch, "script": "x"}]:
        with pytest.raises(ValueError, match="exactly"):
            source.apply(bad)
    for key in [[], receipt["file"], None, receipt["sha256"][:-1], "../outside"]:
        with pytest.raises(ValueError, match="this session"):
            source.read(key)
    (tmp_path / receipt["file"]).write_bytes(b"a\r\nb")
    with pytest.raises(ValueError, match="SHA-256"):
        source.apply(patch)
    with pytest.raises(ValueError, match="SHA-256"):
        source.record(text)
    (tmp_path / receipt["file"]).unlink()
    with pytest.raises(ValueError, match="missing"):
        source.read(receipt["sha256"])


def test_size_is_checked_on_expanded_utf8_and_changed_file_before_use(tmp_path):
    source = Sources(tmp_path, max_bytes=5)
    receipt = source.record("日\nx")
    assert source.apply(_patch(receipt, _edit(1, 1, "月\n"))) == "月\nx"
    with pytest.raises(ValueError, match="7 UTF-8 bytes.*5 bytes"):
        source.apply(_patch(receipt, _edit(2, 1, "月")))
    with pytest.raises(ValueError, match="6 UTF-8 bytes.*5 bytes"):
        source.record("日月")
    (tmp_path / receipt["file"]).write_bytes(b"12345678")
    with pytest.raises(ValueError, match="8 UTF-8 bytes.*5 bytes"):
        source.read(receipt["sha256"])


def test_concurrent_receipts_cannot_confuse_two_sources(tmp_path):
    source = Sources(tmp_path)
    texts = ["1\n", "2\n"] * 4
    with ThreadPoolExecutor(max_workers=2) as tasks:
        receipts = list(tasks.map(source.record, texts))
    assert len({r["file"] for r in receipts}) == 2
    assert [source.read(r["sha256"]) for r in receipts] == texts
