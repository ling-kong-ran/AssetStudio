import os
import zlib

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from core_daemon.workflow.checkpointer import WorkflowSerializer


def test_large_repeated_evidence_round_trips_and_legacy_values_still_load():
    serde = WorkflowSerializer()
    payload = {"channel_values": {"parts": [{"finish": "磨砂的锻造铜", "score": 7.8}] * 6000}}
    legacy = JsonPlusSerializer().dumps_typed(payload)
    packed = serde.dumps_typed(payload)
    assert len(packed[1]) < len(legacy[1]) // 10
    assert serde.loads_typed(legacy) == serde.loads_typed(packed) == payload
    for value in (b"x" * 80000, {"score": 2}, None, {"image": os.urandom(90000)}):
        assert serde.dumps_typed(value) == JsonPlusSerializer().dumps_typed(value)
    for broken in (packed[1][:-1], packed[1] + b"unexpected"):
        with pytest.raises(ValueError):
            serde.loads_typed((packed[0], broken))
    serde._limit = 120
    with pytest.raises(ValueError):
        serde.loads_typed((packed[0], zlib.compress(b"z" * 121)))


def test_reviewed_candidate_cannot_be_displaced_by_unreviewed_draft():
    from core_daemon.workflow.model3d.surface import promote

    first = {"attempts": 1, "glbPath": "draft", "checks": {"score": 8, "ok": False}}
    second = {
        "attempts": 2,
        "glbPath": "second",
        "checks": {"score": 8, "ok": False},
        "review": {"accept": False, "score": 7},
    }
    third = {
        "attempts": 3,
        "glbPath": "third",
        "checks": {"score": 7, "ok": False},
        "review": {"accept": False, "score": 5},
    }
    assert promote(first, second, reviewed=True)["glbPath"] == "second"
    assert promote({**second, "others": [first]}, third, reviewed=True)["glbPath"] == "second"
    assert promote(second, {**third, "checks": {"score": 6, "ok": True}}, reviewed=True)["glbPath"] == "third"
