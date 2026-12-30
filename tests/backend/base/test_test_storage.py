"""Real temporary folders must stay off the system disk when the checkout is elsewhere."""
import os
import sys
import tempfile
from pathlib import Path

from places import ROOT


def test_temporary_files_and_workers_follow_checkout(tmp_path, pytestconfig):
    directory = Path(tempfile.gettempdir()).resolve()
    assert directory.drive == ROOT.drive
    assert all(Path(os.environ[k]).resolve() == directory for k in ("TEMP", "TMP", "TMPDIR", "PYTEST_DEBUG_TEMPROOT"))
    # A caller can explicitly select --basetemp. xdist also sets this option internally for each worker.
    args = getattr(pytestconfig, "workerinput", {}).get("mainargv", pytestconfig.invocation_params.args)
    if not any(str(arg).split("=", 1)[0] == "--basetemp" for arg in args):
        assert tmp_path.resolve().is_relative_to(directory)
    with tempfile.TemporaryDirectory() as generated:
        assert Path(generated).parent.resolve() == directory
    if sys.pycache_prefix and Path(sys.pycache_prefix).name == "assetstudio-test-bytecode":
        assert Path(sys.pycache_prefix).resolve().parent == directory
