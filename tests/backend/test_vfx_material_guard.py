"""Re-run the historical design corpus through the real texture stage, no provider or licences required."""
import json
from pathlib import Path

from core_daemon import planner
from core_daemon.workflow.vfx_steps import steps


ARCHIVE = Path(__file__).resolve().parents[2]/"docs/vfx-evidence/agy.json"


def graphs():
    for row in json.loads(ARCHIVE.read_bytes())["results"]:
        if "plan" in row:
            yield row["id"], planner.validate_vfx_graph_input(row["plan"]["graph"])


def test_default_requests_never_pick_layers_by_appearance():
    for name, graph in graphs():
        state = {"graph": graph, "prompt": "stone and rain", "color": "#fa6918"}
        assert steps._texture_targets(state, graph) == [], name


def test_no_automatic_or_explicit_write_to_named_volume():
    from vfx_designs import synthetic
    graph = synthetic("campfire")["graph"]
    layer = graph["layers"][2]
    graph = steps.valid_graph(graph)
    assert steps._texture_targets({},graph)==[]
    assert steps._texture_targets({"textureLayers":[layer["id"]]},graph)==[]


def test_intentional_replacement_is_distinct_from_default():
    graph = dict(graphs())["h03"]
    layer = graph["layers"][0]
    assert steps._texture_targets({},graph)==[]
    assert steps._texture_targets({"textureLayers":[]},graph)==[]
    target = {"textureLayers":[layer["id"]]}
    assert steps._texture_targets(target,graph)==[layer["id"]]
    layer["locked"]=True
    assert steps._texture_targets(target,graph)==[]
    layer["locked"]=False
    layer["visible"]=False
    assert steps._texture_targets(target,graph)==[]
