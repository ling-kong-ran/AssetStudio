import functools
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Tests and helpers import one another by name, whatever folder they are in. No two files may have the same name.
sys.path.insert(0, str(Path(__file__).resolve().parent / "helpers"))
from places import FOLDERS, ROOT  # noqa: E402


def _test_storage() -> None:
    """Select the checkout volume before workers, bytecode caches and subprocesses start.

    The desktop shell limits library paths to 100 characters. Keep the base short on
    Windows, also for nested checkouts. Pytest creates a numbered directory per run.
    """
    root = ROOT / ".cache" / "tmp"
    if os.name == "nt" and len(str(root)) > 60:
        root = Path(ROOT.anchor) / "AssetStudio-Tests" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TMP", "TEMP", "PYTEST_DEBUG_TEMPROOT"):
        os.environ[key] = str(root)
    # Python caches gettempdir() even if a plugin queried it before this conftest.
    tempfile.tempdir = str(root)


_test_storage()


def _keep_compiled_tests() -> None:
    """Some shells (coding agents among them) set PYTHONDONTWRITEBYTECODE to keep the source tree clean. Without cached
    bytecode every worker compiles and rewrites all test modules again, and so does each Python the tests start. Keep
    the cache, outside the source tree. Runs before the workers start, which inherit these variables."""
    if not sys.dont_write_bytecode:
        return
    sys.dont_write_bytecode = False
    os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
    if sys.pycache_prefix is None:
        sys.pycache_prefix = str(Path(tempfile.gettempdir()) / "assetstudio-test-bytecode")
        os.environ["PYTHONPYCACHEPREFIX"] = sys.pycache_prefix


_keep_compiled_tests()

sys.path[:0] = [str(folder) for folder in FOLDERS if str(folder) not in sys.path]

from blender_env import has_blender  # noqa: E402

# Maintainers check the closed cloud server out as `private/`. Its code, scripts and cloud fixture join the path when
# it is there; tests that need a real cloud are skipped without it (cloud_fixture.py).
PRIVATE = ROOT / "private"
for entry in (PRIVATE, PRIVATE / "scripts", PRIVATE / "tests" / "backend"):
    if entry.is_dir() and str(entry) not in sys.path:
        sys.path.append(str(entry))

try:
    from cloud_server_fixture import preset_cloud, preset_logged_out, preset_login  # noqa: F401  (fixtures)
except ImportError:
    def _needs_cloud():
        pytest.skip("needs the closed cloud server checked out as private/")

    preset_cloud = pytest.fixture(name="preset_cloud")(_needs_cloud)
    preset_logged_out = pytest.fixture(name="preset_logged_out")(_needs_cloud)
    preset_login = pytest.fixture(name="preset_login")(_needs_cloud)


@pytest.fixture(scope="session")
def page_browser():
    """Skips where the pages of the app cannot be drawn: no standalone Chromium, or no Node to build them."""
    from core_daemon import headless, installed_browser
    from core_daemon.store import Problem

    try:
        headless.which()
        for page in headless.PAGES:
            headless.script(page)
    except (Problem, installed_browser.BrowserMissing) as exc:
        pytest.skip(str(exc))


def pytest_configure(config):
    if "ASSET_STUDIO_DATA_DIR" not in os.environ:
        library = tempfile.TemporaryDirectory(prefix="assetstudio-oss-tests-")
        os.environ["ASSET_STUDIO_DATA_DIR"] = library.name
        config.add_cleanup(library.cleanup)
        config.add_cleanup(lambda: os.environ.pop("ASSET_STUDIO_DATA_DIR", None))
    config.addinivalue_line("markers", "blender: needs a local Blender executable; skipped when none is discoverable")


def _group_shared_fixtures(items) -> None:
    """With `-n N --dist loadgroup` tests spread over the workers one by one. A test that uses a fixture shared by
    several tests (module, class or package scope: a built model, a running server) stays on one worker with the rest
    of its module, so that fixture is made once."""
    for item in items:
        info = getattr(item, "_fixtureinfo", None)
        if info is None:
            continue
        if any(defs and defs[-1].scope in ("module", "class", "package") for defs in info.name2fixturedefs.values()):
            item.add_marker(pytest.mark.xdist_group(item.module.__name__))


def pytest_collection_modifyitems(config, items):
    _group_shared_fixtures(items)
    if has_blender():
        return
    skip = pytest.mark.skip(reason="Blender executable not available")
    for item in items:
        if "blender" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _a_computer_that_can_simulate():
    """Whether gas can be simulated decides how far a design gets. The question starts a browser, so tests answer it.

    Like the ones below it has a patch of its own. A fixture for every test that asks for `monkeypatch` sets that one up before the
    others, so it is undone after them: what a test replaced a second time would then stay replaced in all tests that follow."""
    from core_daemon.vfx import gas

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gas, "_card", [""])
        yield


@functools.cache
def _their_programs(path: str | None) -> set[str]:
    """The agent programs of whoever runs the tests. Looking through a long PATH takes a tenth of a second on Windows, so once is enough."""
    from core_daemon.ai import programs

    return {found for program in programs.PROGRAMS.values() for name in program.binaries if (found := shutil.which(name, path=path))}


@pytest.fixture(autouse=True)
def _the_same_agent_program_everywhere():
    """Which agent programs whoever runs the tests has installed changes nothing: every test finds one, the same on every computer, and
    nothing can be started where it is said to lie, so no stand-in in the wrong place lets a real model answer with their account. The
    stand-ins a test puts on PATH work, and then they are the only ones."""
    import cv2  # noqa: F401  (its first import puts a folder on PATH, which is not a stand-in)

    from core_daemon.ai import programs

    path = os.environ.get("PATH")
    theirs, look, there = _their_programs(path), programs._which_cli, programs.PROGRAMS["claude"].binaries[0]
    known = {name for program in programs.PROGRAMS.values() for name in program.binaries}

    def find(name):
        if name in known and os.environ.get("PATH") == path:  # no stand-in was put on it
            return f"/never/started/{name}" if name == there else None
        return found if (found := look(name)) not in theirs else None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(programs, "_which_cli", find)
        yield


@pytest.fixture(scope="session", autouse=True)
def _nobody_is_trusted():
    from no_authorities import trust_nobody

    with pytest.MonkeyPatch.context() as patch:
        trust_nobody(patch)
        yield


@pytest.fixture(scope="session", autouse=True)
def light_around():
    """The light from all around in an exported scene is taken in a browser. Exports in tests get an even one; the value is what takes
    the real one (test_scene_look.py)."""
    import numpy as np

    from core_daemon.vfx import stage

    def even(built, height):
        return np.full((height, 2 * height, 3), 0.5)

    even.real = stage.around
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage, "around", even)
        yield even.real


@pytest.fixture(autouse=True)
def _no_agent_draws(tmp_path):
    """Without an image channel the installed agent program is asked for pictures. That would use the account of whoever runs
    the tests, so here there is none; a test that brings its own asks for `agent_draws`. It has a patch of its own, so that a
    test that takes back its patches does not take back this one."""
    from core_daemon.ai import work
    from core_daemon.ai.flow import browser
    from core_daemon.store import Problem

    def none(ctx):
        raise Problem(422, "no agent program here", code="NO_AGENT_CLI")

    looked_up = work.drawing_program
    with pytest.MonkeyPatch.context() as patch:
        # Tests cannot select or change the OS user's real Google Flow session.
        patch.setattr(browser, "profile_root", lambda: tmp_path / "private-flow")
        patch.setattr(work, "drawing_program", none)
        yield lambda: patch.setattr(work, "drawing_program", looked_up)


@pytest.fixture
def agent_draws(_no_agent_draws):
    _no_agent_draws()


@pytest.fixture(autouse=True)
def _release_preset_store():
    """The preset store serves one Store per process and `create_app` / `create_compact_mcp` bind it. Release it after
    every test, so the account of one test (its session token, remembered catalogue) never answers in the next."""
    yield
    from core_daemon.presets import store as preset_store

    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


@pytest.fixture(autouse=True)
def _keep_workflows():
    """Tests replace and unregister built-in workflows. Put back what was there, so the next test on this worker still
    finds them: an imported module registers its workflow only once."""
    registry = sys.modules.get("core_daemon.workflow.registry")
    before = registry.all() if registry else []
    yield
    for definition in before:
        if registry.find(definition.id) is not definition:
            registry.register(definition)
