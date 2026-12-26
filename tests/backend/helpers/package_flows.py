"""The sample package as a workflow of the app with its real step kinds, and what stands in for the outside: the person's model, image
channel and agent program, and the calculation on our server. Nothing else is made up."""

from __future__ import annotations

import dataclasses
import io
import json
import re
from typing import Any

from PIL import Image

import workflow_package_fixture as fx
from core_daemon.workflow import registry
from core_daemon.workflow.kinds.base import Product, Step
from core_daemon.workflow.package import build, front as fronts
from every_step import Flow, Session, World, picture
from glb_fixture import sample_glb

ID = "demo.package"
ENTRIES = [{"id": one, "name": f"A {one}", "weight": n + 1} for n, one in enumerate(("cup", "pan", "jug"))]


def _layout(step: Step) -> dict[str, Any]:
    given = step.settings["values"]
    return {"margin": 0.1, "ink": "#203040", "first": given["ids"][0], "grid": "two" if len(given["weights"]) > 1 else "one"}


KINDS = {name: dataclasses.replace(kind, run=_layout) if name == "cloud" else kind for name, kind in fx.PRODUCT.kinds.items()}
PRODUCT = Product(KINDS, fx.PRODUCT.operations, fx.PRODUCT.parts)
PACKAGE = fx.read_sample(product=PRODUCT)


def register() -> None:
    """Not when this is imported: the other tests of the same worker look at everything that is registered."""
    registry.register(fx.voice())
    # In a workshop of its own: the registry takes one workflow for each, and only that of the app.
    registry.register(dataclasses.replace(build.definition(
        json.loads(json.dumps(fronts.front(PACKAGE))), id=ID, label="Guide", version=1, opened=lambda: PACKAGE, product=PRODUCT), domain=ID))


def unregister() -> None:
    registry.unregister(ID)
    registry.unregister("demo.voice")


def _answer(question: str) -> dict[str, Any]:
    if "Plan a small illustrated guide" in question:
        return {"title": "In the kitchen", "paper": "#ffeedd", "entries": ENTRIES}
    if "Does this picture show" in question:
        return {"score": 8, "change": ""}
    assert "Judge every page" in question, question
    return {"score": 9, "changes": []}


def _drawn(request: str) -> bytes:
    """A small picture in the shape that was asked for, and with nothing around it when that was asked for."""
    width, height = map(int, re.search(r"(\d{3,4})x(\d{3,4})", request).groups())
    data = picture(re.sub(r"[0-9a-f]{32}", "", request) if request.startswith("{") else _said(request), (width // 32, height // 32))
    if "transparent" not in request:
        return data
    with Image.open(io.BytesIO(data)) as solid:
        clear = solid.convert("RGBA")
    clear.paste((0, 0, 0, 0), (0, 0, clear.width, 2))
    out = io.BytesIO()
    clear.save(out, "PNG")
    return out.getvalue()


def _said(form: str) -> str:
    """The prompt in a request that also has pictures, whose borders are other ones every time."""
    return re.search(r'name="prompt"\s+(.*?)\s+--', form, re.DOTALL)[1]


def _build(session: Session) -> dict[str, Any]:
    """One model in its folder, the other one in the library, as the tools of the app leave them."""
    assert (session.dir / "sheet.png").is_file() and (session.dir / "stand.glb").is_file(), sorted(session.dir.iterdir())
    (session.dir / "book.glb").write_bytes(sample_glb())
    box = session.store.import_bytes(sample_glb(), "box.glb", source="mcp")
    return {"book": "book.glb", "box": box["id"], "report": "as asked"}


def answers(world: World) -> None:
    register()
    world.channels()
    world.model, world.draw, world.agent = _answer, _drawn, _build


def begin(world: World) -> dict[str, Any]:
    uploads = world.store.exports / "agent_attachments"
    uploads.mkdir(parents=True, exist_ok=True)
    (uploads / "kitchen.png").write_bytes(picture("a kitchen"))
    stand = world.store.import_bytes(sample_glb(), "stand.glb", source="local")
    return {**fx.FORM, "references": [{"type": "picture", "path": str(uploads / "kitchen.png")}], "context": {"assetId": stand["id"]}}


def decide(request: dict[str, Any]) -> dict[str, Any]:
    fields = {"title": "Kitchen", "lead": "cup", "copies": 2}
    said: dict[str, Any] = {"action": "approve", "formValues": {one["id"]: fields[one["id"]] for one in request["data"]["fields"]}}
    if request["data"]["ask"] == "pick":
        said["itemDecisions"] = {request["items"][1]["id"]: {"pick": True}}
    return said


FLOWS = {flow.name: flow for flow in (
    Flow("every kind of step", ID, "change", begin, answers, stops={"agree": True, "look": True, "sample": True, "accept": True}, decide=decide, needs_blender=True),
)}
