"""Compare pure trajectory fixtures and workflow records. No renderer or model calls."""
import numpy as np
from PIL import Image

from core_daemon.workflow.vfx_steps import distinct, library


def data(*, reverse=False, size=11, vertical=False, channel=0, idle=0):
    # Single active monochrome region moving across a matrix. The fixture
    # deliberately has no production material or particle provider.
    items = []
    for t in range(-idle, size+idle):
        grid = np.full((48, 48, 3), [17, 21, 28], dtype=np.uint8)
        if 0 <= t < size:
            at = round(3 + 33*(t/(size-1)))
            grid[19:27, at:at+7, channel] = 224
        if vertical:
            grid = grid.transpose(1,0,2)
        if reverse:
            grid = grid[:,::-1]
        items.append(Image.fromarray(grid))
    return distinct.measure(items)


def test_detect_mirror_recolour_retime_with_extra_idle_time():
    a, b = data(), data(reverse=True, size=19, channel=1, idle=4)
    assert distinct.match(a, "hit/cut", b, "hit/cut")["similar"]
    changed = data(vertical=True)
    assert not distinct.match(a, "hit/cut", changed, "hit/cut")["similar"]
    assert distinct.match(a, "hit/cut", a, "hit/other")["similar"]
    assert distinct.measure([]) is None
    assert distinct.measure([Image.new("RGB",(48,48),(17,21,28))]*3) is None


def test_ignore_supporting_sparks_and_preserve_different_origins():
    graph = {"layers":[{"medium":{"mode":"cut"}},{"medium":{"mode":"spark"}},
                       {"medium":{"mode":"seal"}, "visible":False}]}
    assert distinct.mechanism(graph) == "hit/cut"
    assert distinct.mechanism({**graph, "design":{"loop":True}}) == "loop/cut"


def test_newest_representative_and_project_isolation(monkeypatch):
    a = data()
    monkeypatch.setattr(library, "_profile", lambda row, root: a)
    def row(key, updated, project="one"):
        return {"runId": key, "mechanism":"hit/cut", "updatedAt":updated, "name":key,
                "variants":[], "projectId":project}
    groups = library._group([row("skin",91),row("best",94),row("other",92,"two")], None)
    assert [r["runId"] for r in groups] == ["best","other"]
    assert groups[0]["variants"][0]["runId"] == "skin"
