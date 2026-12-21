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
    import cloud_server_fixture as _csf
    from cloud_server_fixture import preset_cloud, preset_logged_out, preset_login  # noqa: F401  (fixtures)

    def _patch_cloud_server_fixture() -> None:
        """Supply explicit skeletonStandard="quaternius_ual" when building the synthetic test pack from demo_walk_cycle."""
        import json as _json
        from core_daemon import motion_edit as _me

        _orig_derive = _csf._derive_motion_glb
        _orig_build = _csf.build_synthetic_pack

        def _derive_with_standard(base_bytes, clip_name, *, frames=41, hip_y_profile="flat", hip_y_offset=0.0):
            _orig_cls = _me._SampledClip

            class _UALSampledClip(_orig_cls):
                def __init__(self, doc, anim_index=0, fps=None, **kwargs):
                    kwargs.setdefault("skeleton_standard", "quaternius_ual")
                    super().__init__(doc, anim_index, fps, **kwargs)

            _me._SampledClip = _UALSampledClip
            try:
                return _orig_derive(
                    base_bytes,
                    clip_name,
                    frames=frames,
                    hip_y_profile=hip_y_profile,
                    hip_y_offset=hip_y_offset,
                )
            finally:
                _me._SampledClip = _orig_cls

        _TAG_TO_CATEGORY = {
            "基础移动": "locomotion",
            "近战格斗": "combat",
            "施法远程": "magic",
            "闪避受击": "combat",
            "互动演绎": "emote",
        }

        def _build_with_motion_meta(root):
            pack_dir = _orig_build(root)
            motion_root = Path(pack_dir) / "motion"
            if motion_root.is_dir():
                for meta_path in motion_root.glob("*/meta.json"):
                    doc = _json.loads(meta_path.read_text(encoding="utf-8"))
                    meta = doc.setdefault("meta", {})
                    meta.setdefault("skeletonStandard", "quaternius_ual")
                    if "motionCategory" not in meta:
                        tags = meta.get("tags") or []
                        cat = next((_TAG_TO_CATEGORY[t] for t in tags if t in _TAG_TO_CATEGORY), "locomotion")
                        meta["motionCategory"] = cat
                    meta_path.write_text(_json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return pack_dir

        _csf._derive_motion_glb = _derive_with_standard
        _csf.build_synthetic_pack = _build_with_motion_meta

    _patch_cloud_server_fixture()
except ImportError:
    def _needs_cloud():
        pytest.skip("needs the closed cloud server checked out as private/")

    preset_cloud = pytest.fixture(name="preset_cloud")(_needs_cloud)
    preset_logged_out = pytest.fixture(name="preset_logged_out")(_needs_cloud)
    preset_login = pytest.fixture(name="preset_login")(_needs_cloud)


def _short_windows_basetemp(config) -> None:
    """Windows refuses paths over 260 characters, and the desktop shell refuses library folders deeper than 100
    characters (desktop/library.cjs). Tests build libraries in their temp folders, so a deep system temp folder (a
    sandbox, for example) is replaced by a short one when one can be created."""
    if os.name != "nt" or config.option.basetemp or len(tempfile.gettempdir()) <= 60:
        return
    for root in (Path.home(), Path(os.environ.get("SystemDrive", "C:") + "\\")):
        candidate = root / "ast-pytest"
        try:
            candidate.mkdir(exist_ok=True)
            (candidate / ".probe").write_bytes(b"")
            (candidate / ".probe").unlink()
        except OSError:
            continue
        config.option.basetemp = str(candidate)
        return


def pytest_configure(config):
    _short_windows_basetemp(config)
    os.environ.setdefault("ASSET_STUDIO_DATA_DIR", tempfile.mkdtemp(prefix="assetstudio-oss-tests-"))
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
def _release_preset_store():
    """The preset store serves one Store per process and `create_app` / `create_compact_mcp` bind it. Release it after
    every test, so the account of one test (its session token, remembered catalogue) never answers in the next."""
    yield
    from core_daemon import preset_store

    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)
