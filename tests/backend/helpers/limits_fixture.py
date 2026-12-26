"""The limits of the app as a person would have changed them in Settings > Limits."""
import json
from contextlib import contextmanager

from core_daemon import const


@contextmanager
def changed(folder, **values):
    """`changed(tmp_path, wait__blender=42)`: minutes, GB or a count, as in the settings. What asks for the limit from now on gets it."""
    before = const.file()
    const.use(folder)
    own = const.file()
    had = own.read_bytes() if own.exists() else None
    own.write_text(json.dumps({name.replace("__", "."): value for name, value in values.items()}), encoding="utf-8")
    try:
        yield
    finally:
        own.write_bytes(had) if had is not None else own.unlink()  # `folder` may be the library that counted before
        const.use(before.parent if before else folder / "nobody")
