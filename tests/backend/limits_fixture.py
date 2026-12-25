"""The limits of the app as a person would have changed them in Settings > Limits."""
import json
from contextlib import contextmanager

from core_daemon import const


@contextmanager
def changed(folder, **values):
    """`changed(tmp_path, wait__blender=42)`: minutes, GB or a count, as in the settings. What asks for the limit from now on gets it."""
    before = const.file()
    const.use(folder)
    const.file().write_text(json.dumps({name.replace("__", "."): value for name, value in values.items()}), encoding="utf-8")
    try:
        yield
    finally:
        const.use(before.parent if before else folder / "nobody")
