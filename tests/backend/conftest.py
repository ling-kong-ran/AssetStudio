import os
import sys
import tempfile
from pathlib import Path

import pytest

from blender_env import has_blender

# Maintainers check the closed cloud server out as `private/`. Its code, scripts and cloud fixture join the path when
# it is there; tests that need a real cloud are skipped without it (cloud_fixture.py).
PRIVATE = Path(__file__).resolve().parents[2] / "private"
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


def pytest_configure(config):
    os.environ.setdefault("ASSET_STUDIO_DATA_DIR", tempfile.mkdtemp(prefix="assetstudio-oss-tests-"))
    config.addinivalue_line("markers", "blender: needs a local Blender executable; skipped when none is discoverable")


def pytest_collection_modifyitems(config, items):
    if has_blender():
        return
    skip = pytest.mark.skip(reason="Blender executable not available")
    for item in items:
        if "blender" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _release_preset_store():
    """The preset store serves one Store per process and `create_app` / `create_compact_mcp` bind it. Release it after
    every test, so the account of one test (its session token, remembered catalogue) never answers in the next."""
    yield
    from core_daemon import preset_store

    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)
