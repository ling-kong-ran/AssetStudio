"""store.long_path: only Windows paths that would pass the 260-character limit get the extended-length prefix."""
import ntpath
import types

from core_daemon import store


def _windows(monkeypatch):
    monkeypatch.setattr(store, "os", types.SimpleNamespace(name="nt", path=ntpath))


def test_other_systems_are_untouched():
    long = store.Path("/x" * 200)
    assert store.long_path(long, 72) is long


def test_short_windows_paths_are_untouched(monkeypatch):
    _windows(monkeypatch)
    short = store.Path("C:\\Library\\objects")
    assert store.long_path(short, 72) is short


def test_long_windows_paths_get_the_extended_prefix(monkeypatch):
    _windows(monkeypatch)
    deep = "C:\\" + "\\".join(["folder"] * 30) + "\\objects"
    assert str(store.long_path(store.Path(deep), 72)) == "\\\\?\\" + deep
    unc = "\\\\server\\share\\" + "\\".join(["folder"] * 30)
    assert str(store.long_path(store.Path(unc), 72)) == "\\\\?\\UNC\\server\\share\\" + "\\".join(["folder"] * 30)
    prefixed = store.Path("\\\\?\\" + deep)
    assert store.long_path(prefixed, 72) is prefixed
    # `room` is what lies below the folder: a folder that fits alone is prefixed when its files would not
    edge = "C:\\" + "a" * 200
    assert store.long_path(store.Path(edge)) == store.Path(edge)
    assert str(store.long_path(store.Path(edge), 72)).startswith("\\\\?\\")
