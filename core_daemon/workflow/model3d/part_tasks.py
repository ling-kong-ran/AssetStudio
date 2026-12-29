"""Schedule component work and checks from explicit dependencies, retaining only current evidence."""

from __future__ import annotations

from ...i18n import tr
from ...store import Problem
from .. import dependencies, gates
from . import module_plan, part_views, plan


def applicable(state):
    """A wait already started by an older contract keeps its original child identities and checkpoints."""
    if (state.get("built") or state.get("workQueue") or state.get("rebuild")
            or state.get("repaint") or state.get("inputKind") == "edit"):
        return False
    contract = state.get("planWorkers")
    return contract == "reviewAll" or (contract is True and any(
        state["components"][cid].get("dependsOn") for cid in state["order"]))


def revision(state, jobs):
    """Overlap mandatory independent builds with their own checks. No consumers are released here.

    The normal wait_views step validates the answers again after all palette changes. An optional
    build may revert to the previous mesh and uses the original barrier and retry contract.
    """
    if (not state.get("reviewRevisions") or len(jobs) < 2 or not all(job["required"] for job in jobs)
            or state.get("context") or state.get("workQueue") or state.get("repaint")):
        return gates.wait_children(jobs), {}
    specs = {job["key"]: job for job in jobs}
    schedule = {key: [] for key in specs}
    checks = {}
    for key, job in specs.items():
        members = job["input"]["members"] if job["graph"] == "module" else [key]
        for cid in members:
            check = f"views.{cid}"
            if check in schedule:
                raise part_views._missing(cid)
            checks[check] = cid
            schedule[check] = [key]
    dependencies.validate(schedule)
    done, results, built, assignments, early = {}, {}, {}, {}, {}

    def make(key):
        if key in specs:
            return specs[key]
        cid = checks[key]
        baseline = part_views.finish_comparisons(state, {cid: built[cid]})
        given = part_views._assignment({**state, "built": built, "finishComparisons": baseline}, cid)
        assignments[cid] = given
        return {"graph": "views", "key": key, "title": given["component"].get("label") or cid,
                "required": True, "input": {**given, "componentId": cid}}

    def receive(result):
        key = result["key"]
        if result["status"] != "completed":
            raise Problem(422, result.get("error") or tr("部件制作没有完成：{id}", id=key), code="WORKFLOW_DEPENDENCIES")
        if key in specs:
            results[key] = result
            for row in module_plan.member_results([specs[key]], [result]):
                cid, part = row["key"], row.get("output") or {}
                part_views.checked_mesh(cid, part)
                built[cid] = part
        else:
            cid = checks[key]
            given = assignments[cid]
            report, findings = part_views.received_report(cid, given, result.get("output") or {})
            early[cid] = (given, {**report, **findings, "binding": given["sheet"]["binding"]})
            if not findings["passed"]:
                return "reject"
        done[key] = True
        return True

    gates.wait_plan(schedule, done, make, receive, whole=True)
    return [results[key] for key in specs], early


def retain_revision(state, built, early):
    """Never transfer a comparison to a different model, view, feature list or instruction."""
    retained = []
    for cid, part in built.items():
        if cid not in early:
            continue
        given, report = early[cid]
        if given == part_views._assignment({**state, "built": built}, cid):
            built[cid] = {**part, "viewReview": report}
            retained.append(cid)
    return retained


def _tasks(state, needs):
    """A declared module shares one worker when its members have the same prerequisites."""
    modules = plan.grouped(state)
    groups = {}
    for cid, sources in needs.items():
        owner = state["components"][cid]["assembly"] if modules else cid
        groups.setdefault((owner, frozenset(sources)), []).append(cid)
    workers, checks, schedule = {}, {}, {}
    # A new contract releases each comparison as soon as its own GLB exists, including independent leaf parts.
    reviews = set(needs) if state.get("planWorkers") == "reviewAll" else {cid for sources in needs.values() for cid in sources}
    # Dots are outside the model's part and module id grammar. Only these maps establish task roles.
    for (owner, sources), members in groups.items():
        key = owner if owner not in workers else f"{owner}.group.{len(workers)}"
        workers[key] = members
        schedule[key] = [f"views.{cid}" for cid in needs if cid in sources]
        for cid in members:
            if cid in reviews:
                view = f"views.{cid}"
                schedule[view] = [key]
                checks[view] = cid
    dependencies.validate(schedule)
    return workers, checks, schedule


def construct(state):
    """Wait only for the inputs of each worker. Unrelated workers never supply implicit context."""
    needs = part_views._needs(state)
    workers, checks, schedule = _tasks(state, needs)
    built, patches, jobs, done, paired = {}, {}, {}, {}, {}

    def make(key):
        if key in checks:
            cid = checks[key]
            given = part_views._assignment({**state, "built": built}, cid)
            if given.get("requiredFeatures"):
                paired.pop(cid, None)
            if cid in paired:
                given["pairedReview"] = paired[cid]
                part_views.verified_pair(given)
            return {"graph": "views", "key": key, "title": given["component"].get("label") or cid,
                    "required": True, "input": {**given, "componentId": cid}}
        group = workers[key]
        for cid in group:
            part_views.checked_sheet(state, cid)
        upstream = {dep: built[dep] for cid in group for dep in needs[cid]}
        spec, = plan.part_children({**state, "built": upstream}, group)
        if (state.get("pairReviews") and spec["graph"] == "build" and not spec["input"].get("request")
                and not (state.get("viewRequests") or {}).get(group[0])):
            spec["input"]["pairReviews"] = True
        jobs[key] = {**spec, "key": key}
        return jobs[key]

    def receive(result):
        key = result["key"]
        if result["status"] != "completed":
            raise Problem(422, result.get("error") or tr("部件制作没有完成：{id}", id=key), code="WORKFLOW_DEPENDENCIES")
        if key in checks:
            cid = checks[key]
            given = part_views._assignment({**state, "built": built}, cid)
            report = result.get("output") or {}
            if cid in paired and report != part_views.verified_pair({**given, "pairedReview": paired[cid]}):
                raise part_views._missing(cid)
            report, findings = part_views.received_report(cid, given, report)
            reviewed = {**report, **findings, "binding": given["sheet"]["binding"]}
            built[cid] = {**built[cid], "viewReview": reviewed}
            if not findings["passed"]:
                # A valid mismatch goes to the local repair gate. It unlocks no consumer of this model.
                return "reject" if state.get("planWorkers") == "reviewAll" else False
        else:
            for row in module_plan.member_results([jobs[key]], [result]):
                cid, part = row["key"], row.get("output") or {}
                part_views.checked_mesh(cid, part)
                if jobs[key]["input"].get("pairReviews") and "pairedReview" in part:
                    paired[cid] = {"report": part["pairedReview"], "review": part.get("review"),
                                   "renders": part.get("renders"), "checks": {"ok": (part.get("checks") or {}).get("ok")}}
                built[cid] = {k: v for k, v in part.items() if k not in ("viewReview", "pairedReview")}
                if row.get("palettePatch"):
                    patches[cid] = row["palettePatch"]
            if patches:
                return False  # No more releases until shared finishes are synchronized and reviewed.
        done[key] = True
        return True

    gates.wait_plan(schedule, done, make, receive, whole=True)
    # Completion order varies with worker latency. Present the approved plan order to the next gate.
    return ({cid: built[cid] for cid in needs if cid in built},
            {cid: patches[cid] for cid in needs if cid in patches})


def remaining(state, built, before_sync):
    """Discard an early consumer of an obsolete prerequisite. Only retained reports enter the final gate."""
    needs = part_views._needs(state)
    changed = {cid for cid, digest in before_sync.items() if built[cid]["sha256"] != digest}
    stale = dependencies.affected(needs, changed)
    for cid in list(built):
        if any(dep in stale for dep in needs[cid]):
            del built[cid]
    queue = {cid: {"stage": "shape", "request": None} for cid in needs if cid not in built}
    reviewed = [cid for cid in needs if cid in built and built[cid].get("viewReview")]
    return queue, reviewed
