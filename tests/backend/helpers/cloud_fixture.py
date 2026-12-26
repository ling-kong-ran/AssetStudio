"""Fixtures that serve a real cloud. The cloud server is closed source and checked out as `private/` by maintainers
(conftest.py puts it on the path); a test module that needs it is skipped without it."""
import pytest

pytest.importorskip("assetstudio_cloud", reason="needs the closed cloud server checked out as private/")

import cloud_server_fixture  # noqa: E402

globals().update({name: value for name, value in vars(cloud_server_fixture).items() if not name.startswith("__")})
