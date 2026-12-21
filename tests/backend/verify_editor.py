"""Run an actual editor, reopen its output, and verify idempotent repeated publishing."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core_daemon.publish import publish
from core_daemon.store import Store
from glb_fixture import sample_glb

root = Path(sys.argv[2]).resolve()
root.mkdir(parents=True, exist_ok=True)
source = Path(sys.argv[3]) if len(sys.argv)>3 else root/"fixture.glb"
if len(sys.argv)<=3:
    source.write_bytes(sample_glb())
store = Store(root)
asset = store.import_path(source, "local")
receipt = publish(store, asset["id"], sys.argv[1])
again = publish(store, asset["id"], sys.argv[1])
assert again["reused"] and again["path"] == receipt["path"]
assert receipt["meshes"] and Path(receipt["path"]).is_file()
print(json.dumps(receipt, ensure_ascii=False))
