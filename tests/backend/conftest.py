import os
import tempfile

import pytest

from blender_env import has_blender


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
