"""Schedule component work and checks from explicit dependencies, retaining only current evidence."""

from __future__ import annotations

from ...i18n import tr
from ...store import Problem
from .. import dependencies, gates
from . import module_plan, part_views, plan, sheets


def applicable(state):
    """A wait already started by an older contract keeps its original child identities and checkpoints."""
    if (state.get("built") or state.get("workQueue") or state.get("rebuild")
            or state.get("repaint") or state.get("inputKind") == "edit"):
        return False
    contract = state.get("planWorkers")
    return contract == "reviewAll" or (contract is True and any(
        state["components"][cid].get("dependsOn") for cid in state["order"]))


def _private_version(state, cid, member, part, patch):
    """Materialize only the worker's own fork. Shared decisions stay with the parent."""
    from . import shared_finishes
    if member.get("finishAccess") != "local" or not patch:
        return part
    if (part.get("checks") or {}).get("ok") is not True:
        return None
    private = {cid: part}
    palette, changed, bindings = shared_finishes.publish(
        gates.context(), state, private, {cid: patch}, {cid: member})
    if cid not in bindings or plan._sync_sibling_palettes(
            {**state, "finishBindings": bindings}, private, palette, set(changed), only={cid}) != {cid}:
        raise part_views._missing(cid)
    return private[cid] if private[cid]["checks"].get("ok") is True else None


def _review_job(state, key, cid, part, assignments):
    baseline = part_views.finish_comparisons(state, {cid: part})
    remaining = {k: row for k, row in (state.get("workQueue") or {}).items() if k != cid}
    given = part_views._assignment({**state, "built": {cid: part}, "workQueue": remaining,
                                   "finishComparisons": baseline}, cid)
    assignments[cid] = given
    return {"graph": "views", "key": key, "title": given["component"].get("label") or cid,
            "required": True, "input": {**given, "componentId": cid}}


def _reviewed(cid, given, result, early):
    report, findings = part_views.received_report(cid, given, result.get("output") or {})
    early[cid] = (given, {**report, **findings, "binding": given["sheet"]["binding"]})
    return findings["passed"]


def _transfer_checks(state, specs, checks):
    """A local decision depends on its own board. Conditional isolation also
    needs the verdicts of fixed, explicitly bound co-owners. No other worker
    contributes context or can delay this check.
    """
    if (not state.get("checkEarlyRepairs") or not state.get("independentWorkers")
            or not state.get("modulePlan") or state.get("viewRequests") or state.get("finishLocks")
            or state.get("circled") or plan._asked_for(state) or gates.retrying()):
        return {}
    last = next((row for row in reversed(state.get("history") or []) if row.get("node") == "highpoly"), {})
    if last.get("finishOnly") or last.get("meshRepair"):
        return {}
    members = {cid: member for job in specs.values() if job["graph"] == "module"
               for cid, member in job["input"]["members"].items()}
    fixed = {key: set(members[cid]["previous"].get("finishIds") or ()) for key, cid in checks.items()
             if members.get(cid, {}).get("finishAccess") == "fixed" and members[cid].get("previous")}
    next_checks = {}
    for key, cid in checks.items():
        if members.get(cid, {}).get("finishAccess") not in ("fixed", "local"):
            continue
        slots = (members[cid].get("previous") or {}).get("finishIds") or ()
        peers = [other for other, ids in fixed.items() if other != key and ids.intersection(slots)]
        next_checks[f"local.{key}"] = [key]
        next_checks[f"shared.{key}"] = [key, *peers]
    return next_checks


def _transfer_question(given):
    # checked_mesh has already verified the bytes. Publishing may give the
    # same GLB another path, but every other input to the reviewer must match.
    part = {k: v for k, v in given["part"].items() if k != "glbPath"}
    return part_views._evidence_hash([{**given, "part": part}, part_views.reference_proof(given)])


def revision(state, jobs, *, staged=None):
    """Overlap mandatory independent builds with their own checks. No consumers are released here.

    Bind a private patch to its final slot before inspection. The normal wait_views step
    validates the answers again after all palette changes. A failed optional revision
    never releases a review and still goes through the original rollback logic.
    """
    optional = frozenset(job["key"] for job in jobs if not job["required"])
    if (not state.get("reviewRevisions") or len(jobs) < 2
            or state.get("context") or state.get("repaint")):
        return gates.wait_children(jobs), {}
    if any(job["graph"] != "module" or not all(
            row.get("previous") and row.get("assemblyRevision")
            for row in job["input"]["members"].values()) for job in jobs if job["key"] in optional):
        return gates.wait_children(jobs), {}
    specs = {job["key"]: job for job in jobs}
    schedule = {key: [] for key in specs}
    checks = {}
    # Mounts are geometry inputs for fit checks, never substitutes for approved dependsOn inputs.
    # Only a *new* source built in this wave can delay a returned member. Thus there can be no
    # cycle between two simultaneous changes. Their final fit is measured again on the assembly.
    interfaces = _new_interfaces(state, specs)
    if any(optional.intersection(inputs.values()) for inputs in interfaces.values()):
        return gates.wait_children(jobs), {}
    # These GLBs are proposals until wait_parts resolves the concurrent writes. Checking
    # their provisional finishes would immediately invalidate the resulting evidence.
    from . import shared_finishes
    pending = shared_finishes.pending_reviews(state, specs)
    # A proposal with an open shared edit has to await publication, but
    # cannot hold unrelated, explicitly scoped siblings in the same wave.
    unresolved = {cid for key in optional for cid, row in specs[key]["input"]["members"].items()
                  if row.get("finishAccess") not in ("fixed", "local")}
    if unresolved and not (state.get("independentWorkers") and state.get("modulePlan")):
        return gates.wait_children(jobs), {}
    pending.update(unresolved)
    for key, job in specs.items():
        schedule[key] = list(dict.fromkeys(interfaces.get(key, {}).values()))
        members = job["input"]["members"] if job["graph"] == "module" else [key]
        for cid in members:
            if cid in pending or cid in (state.get("stagedViews") or {}):
                continue
            check = f"views.{cid}"
            if check in schedule:
                raise part_views._missing(cid)
            checks[check] = cid
            schedule[check] = [key]
    if not checks and not interfaces:
        return gates.wait_children(jobs), {}
    dependencies.validate(schedule)
    done, results, built, assignments, early = {}, {}, {}, {}, {}
    follow = _transfer_checks(state, specs, checks) if staged is not None else {}
    questions = {}

    def make(key):
        if key in follow:
            source, *peers = follow[key]
            cid = checks[source]
            review = early[cid][1]
            if (review["passed"] or not review.get("palettePatch")
                    or key != f"{review.get('finishScope')}.{source}"):
                return None
            # Never treat the old version of a revision in flight as approved.
            changing = set(state.get("rebuild") or ()) | set(state.get("workQueue") or {}) | set(checks.values())
            current = {k: v for k, v in state["built"].items() if k not in changing}
            for item in (source, *peers):
                owner = checks[item]
                current[owner] = {**built[owner], "viewReview": early[owner][1]}
            work = {**state, "built": current, "rebuild": [cid], "workQueue": {}}
            candidate = shared_finishes.preview_transfer(work, cid, current[cid])
            if candidate is None:
                return None
            return _review_job(work, key, cid, candidate, questions)
        if key in specs:
            job = specs[key]
            if key not in interfaces:
                return job
            source = job["input"]
            peers = dict(source.get("siblingBuilt") or {})
            for cid in interfaces[key]:
                peers[cid] = {field: built[cid][field] for field in ("glbPath", "sha256")}
            return {**job, "input": {**source, "siblingBuilt": peers}}
        cid = checks[key]
        return _review_job(state, key, cid, built[cid], assignments)

    def receive(result):
        key = result["key"]
        if key in optional:
            results[key] = result
            if result["status"] != "completed":
                return "reject"
        if result["status"] != "completed":
            raise Problem(422, result.get("error") or tr("部件制作没有完成：{id}", id=key), code="WORKFLOW_DEPENDENCIES")
        if key in follow:
            cid = checks[follow[key][0]]
            given = questions[cid]
            report, findings = part_views.received_report(cid, given, result.get("output") or {})
            staged[cid] = {"question": _transfer_question(given), "report": {**report, **findings,
                           "binding": given["sheet"]["binding"]}}
            if not findings["passed"]:
                return "reject"
        elif key in specs:
            results[key] = result
            members = specs[key]["input"].get("members") or {}
            payload = result.get("output") or {}
            if key in optional and any(
                    ((payload.get("parts") or {}).get(cid, {}).get("checks") or {}).get("ok") is not True
                    for cid in members):
                return "reject"
            for row in module_plan.member_results([specs[key]], [result]):
                cid, part = row["key"], row.get("output") or {}
                part_views.checked_mesh(cid, part)
                if cid not in pending and (part.get("checks") or {}).get("ok") is False:
                    return "reject"
                if cid not in pending:
                    part = _private_version(state, cid, members.get(cid) or {}, part, row.get("palettePatch"))
                    if part is None:
                        return "reject"
                built[cid] = part
        else:
            cid = checks[key]
            if not _reviewed(cid, assignments[cid], result, early):
                return "reject"
        done[key] = True
        return True

    gates.wait_plan(schedule, done, make, receive, whole=True, **({"optional": optional} if optional else {}),
                    **({"settled": follow} if follow else {}))
    return [results[key] for key in specs], early


def _new_interfaces(state, specs):
    if not state.get("workQueue"):
        return {}
    sources = {}
    revisions = {}
    for key, job in specs.items():
        if job["graph"] != "module":
            continue
        members = job["input"]["members"]
        if all(not row.get("previous") for row in members.values()):
            sources.update({cid: key for cid in members})
        elif all(row.get("previous") and row.get("start") == "shape" for row in members.values()):
            revisions[key] = members
    links = {}
    for key, members in revisions.items():
        layout = specs[key]["input"]["layout"]
        for peer in module_plan.task_layout(layout, members, members):
            if peer in sources:
                links.setdefault(key, {})[peer] = sources[peer]
    return links


def retain_revision(state, built, early):
    """Never transfer a comparison to a different model, view, feature list or instruction."""
    retained = []
    for cid, part in built.items():
        staged = (state.get("stagedViews") or {}).get(cid)
        if cid not in early and not staged:
            continue
        given = part_views._assignment({**state, "built": built}, cid)
        if cid in early and given == early[cid][0]:
            report = early[cid][1]
        elif staged and not gates.retrying() and staged["question"] == _transfer_question(given):
            report = staged["report"]
            part_views.checked_report(cid, given, report)
        else:
            continue
        built[cid] = {**part, "viewReview": report}
        retained.append(cid)
    return retained


def retain_rejection(state, cid, prior, current, reason):
    """Do not ask for a new opinion of an unchanged, rejected board after a failed edit."""
    job = (state.get("workQueue") or {}).get(cid) or {}
    report = prior.get("viewReview") or {}
    if (not reason or not state.get("reviewRevisions") or state.get("context") or gates.retrying()
            or report.get("passed") is not False or not report.get("faults")
            or not job.get("fromComparison") or job["fromComparison"] != report.get("comparisonSha256")
            or job.get("stage") not in ("shape", "mat") or job.get("synchronized")
            or not prior.get("sha256") or prior["sha256"] != current.get("sha256")
            or current.get("viewReview") != report):
        return None
    given = part_views._assignment({**state, "built": {**state["built"], cid: current}}, cid)
    if part_views.checked_report(cid, given, report)["passed"]:
        raise part_views._missing(cid)
    return {**job, "rejectedAttempt": {"modelSha256": current["sha256"], "reason": reason}}


def _tasks(state, needs):
    """Keep each design assignment together. A verified projection needs no design answer to start."""
    modules = plan.grouped(state)
    groups = {}
    for cid, sources in needs.items():
        owner = state["components"][cid]["assembly"] if modules else cid
        sheet = (state.get("sheets") or {}).get(cid) or {}
        # The contract flag preserves the child keys of a wait already in flight on upgrade.
        ready_draft = bool(modules and state.get("draftWorkers") and sheet.get("draftSource")
                           and not sheet.get("baseline") and not sheet.get("given"))
        # Assembly membership is independent of a request for a joint design session.
        independent = state.get("independentWorkers")
        joint = independent and state["components"][cid].get("jointDesign")
        separate = cid if independent and not joint else None
        groups.setdefault((owner, frozenset(sources), ready_draft and not joint, separate), []).append(cid)
    workers, checks, schedule = {}, {}, {}
    # A new contract releases each comparison as soon as its own GLB exists, including independent leaf parts.
    reviews = set(needs) if state.get("planWorkers") == "reviewAll" else {cid for sources in needs.values() for cid in sources}
    # Dots are outside the model's part and module id grammar. Only these maps establish task roles.
    for (owner, sources, _, _separate), members in groups.items():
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


def _finish_waves(state, needs, singles):
    """Coalesce connected, immediately compilable projections. Other boards finish independently.

    Grouping by declared keys is only a scheduling decision. The actual repair below
    uses shared_finishes.coordinate, which verifies bindings in each committed GLB.
    """
    by_key, edges = {}, {}
    for cid in singles:
        sheet = state["sheets"].get(cid) or {}
        if sheet.get("baseline"):
            continue
        edges[cid] = set()
        # An image-based or supplied drawing still produces a reviewable procedural mesh.
        # Its material decision need not wait for unrelated shape repairs. Never delay
        # existing projection work on its design latency. Conflicts are settled on publication.
        projected = not sheet and state.get("drawingJobs") and state["components"][cid].get("drawingMethod") == "projection"
        if (not projected and not sheet.get("draftSource")) or sheet.get("given"):
            continue
        for finish in state["components"][cid]["material"].split():
            owner = by_key.setdefault((frozenset(needs[cid]), finish), cid)
            edges[cid].add(owner)
            edges[owner].add(cid)
    waves = {}
    for cid in edges:
        if cid in waves:
            continue
        found, visit = set(), {cid}
        while visit:
            peer = visit.pop()
            found.add(peer)
            visit.update(edges[peer] - found)
        members = tuple(k for k in needs if k in found)
        waves.update(dict.fromkeys(members, members))
    return waves


def _local_jobs(state, built, needs, corrections):
    from . import shared_finishes

    # Send no failed neighbour, old worker conversation, or provisional GLB as a prerequisite.
    assigned = {key: built[key] for cid in corrections for key in (cid, *needs[cid])}
    request = {**state, "built": assigned, "rebuild": list(corrections), "reviewRevisions": True,
               "repairFinishes": shared_finishes.protected_edits(state, built, corrections),
               "workQueue": corrections, "buildFromByPart": {cid: t["stage"] for cid, t in corrections.items()},
               "buildFeedback": {cid: t["request"] for cid, t in corrections.items()}}
    return plan.part_children(request, list(corrections))


def construct(state, *, revisions=None, assignments=None, early=None):
    """Wait only for the inputs of each worker. Unrelated workers never supply implicit context."""
    from . import material_line

    needs = part_views._needs(state)
    workers, checks, schedule = _tasks(state, needs)
    drawings = {f"drawing.{job['key']}": job for job in state.get("drawingJobs", [])}
    samples = material_line.children(state) if drawings else {}
    if drawings:
        members = [job["key"] for job in drawings.values()]
        if (len(drawings) != len(state["drawingJobs"]) or set(members) != set(sheets.pending_sheets(state))
                or any(job["graph"] != "sheet" or job["input"]["component"]["id"] != job["key"] for job in drawings.values())):
            raise Problem(422, tr("收到的四视图与待建零件不一致，请重做四视图"), code="WORKFLOW_SHEET_UNVERIFIED")
        schedule = {**{key: [] for key in samples}, **{key: [] for key in drawings}, **schedule}
        for worker, assigned in workers.items():
            schedule[worker].extend(key for key, job in drawings.items() if job["key"] in assigned)
            schedule[worker].extend(key for key, job in samples.items()
                                    if material_line.needs_samples(job, state["components"], assigned))
        dependencies.validate(schedule)
    built, patches, jobs, done, paired = {}, {}, {}, {}, {}
    # Reserve a stable rollback identity for a rejected prerequisite. A local repair can
    # overlap independent construction. Shared surface decisions still wait for the group.
    prerequisites = {cid for sources in needs.values() for cid in sources}
    repairs, waves, settled, prepared, conditional = {}, {}, {}, {}, {}
    if assignments is None:
        assignments = {}
    if (revisions is not None and state.get("draftWorkers") and state.get("planWorkers") == "reviewAll"
            and not state.get("viewRequests") and not state.get("context") and plan.grouped(state)):
        singles = [cid for key, cid in checks.items() if len(workers[schedule[key][0]]) == 1]
        if state.get("independentWorkers") and len(workers) > 1:
            waves = _finish_waves(state, needs, singles)
            # Reserve one key per possible job. The confirmed bindings may separate a declared group.
            settled = {f"surface.{cid}": [f"views.{other}" for other in group] for cid, group in waves.items()}
            conditional = {f"repair.{cid}": cid for cid in singles}
            settled.update({key: [f"views.{cid}"] for key, cid in conditional.items()})
        else:
            repairs = {key: f"repair.{cid}" for key, cid in checks.items()
                       if cid in prerequisites and cid in singles}
    repair_ids = {child: checks[key] for key, child in repairs.items()}
    surfaces = {f"surface.{cid}": group for cid, group in waves.items()}
    rechecks, questions = {}, {}
    if early is not None and state.get("checkEarlyRepairs"):
        sources = {**conditional, **{f"surface.{cid}": cid for cid in waves}}
        for source, cid in sources.items():
            key = f"recheck.{source}"
            rechecks[key] = cid
            settled[key] = [source]

    def correction(cid, stage):
        prior = built[cid]
        review = prior["viewReview"]
        if (review["passed"] or not review["faults"] or patches
                or (prior.get("checks") or {}).get("ok") is not True
                or (state.get("viewRetries") or {}).get(cid, 0) >= gates.context().policy()["maxRework"]):
            return None
        task = part_views._correction(state, cid, review, review["faults"])
        if task["stage"] == stage:
            return task
        return None

    def pending_job(key):
        if key in surfaces:
            group = surfaces[key]
            if group not in prepared:
                prepared[group] = {}
                changes = {cid: task for cid in group
                           if built[cid]["viewReview"].get("finishScope") != "local"
                           and (task := correction(cid, "mat"))}
                if changes:
                    for spec in _local_jobs(state, built, needs, changes):
                        owner = next(cid for cid in changes if cid in spec["input"]["members"])
                        prepared[group][f"surface.{owner}"] = spec
            return prepared[group].get(key)
        cid = conditional[key]
        # A scoped material transfer writes a new binding. It consumes
        # only its own comparison, even while another shared owner is busy.
        review = built[cid]["viewReview"]
        shape = any(f["fix"] == "shape" for f in review["faults"])
        stage = "mat" if not shape and review.get("finishScope") == "local" else "shape"
        if task := correction(cid, stage):
            spec, = _local_jobs(state, built, needs, {cid: task})
            return spec
        return None

    def make(key):
        if key in samples:
            return samples[key]
        if key in drawings:
            spec = drawings[key]
            return {**spec, "key": key, "input": {**spec["input"], "componentId": spec["key"]}}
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
        if key in rechecks:
            from . import shared_finishes

            cid = rechecks[key]
            source, = settled[key]
            if len(jobs[source]["input"]["members"]) != 1:
                return None
            row, member = revisions[cid], assignments[cid]
            candidate = row["output"]
            if (patches or member.get("finishAccess") not in ("local", "fixed")
                    or (candidate.get("checks") or {}).get("ok") is not True):
                return None
            original = {**state, "built": built, "rebuild": [cid]}
            candidate = _private_version(original, cid, member, candidate, row.get("palettePatch"))
            if not candidate or shared_finishes.pending_initial(state, built, cid, candidate):
                return None
            return _review_job(original, key, cid, candidate, questions)
        if key in settled:
            spec = pending_job(key)
            if spec is None:
                return None
            assignments.update(spec["input"]["members"])
            jobs[key] = {**spec, "key": key}
            return jobs[key]
        if key in repair_ids:
            cid = repair_ids[key]
            prior = built[cid]
            review = prior["viewReview"]
            task = part_views._correction(state, cid, review, review["faults"])
            spec, = _local_jobs(state, built, needs, {cid: task})
            assignments.update(spec["input"]["members"])
            jobs[key] = {**spec, "key": key}
            return jobs[key]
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
        if key in samples:
            state["modulePlan"] = material_line.received(state["modulePlan"], samples[key], result)
        elif key in drawings:
            cid = drawings[key]["key"]
            item, edits, _ = sheets.received(state, cid, result.get("output") or {}, sheets._source(state))
            state["sheets"][cid] = item
            state["components"][cid] = {**state["components"][cid], **edits}
        elif key in rechecks:
            cid = rechecks[key]
            if not _reviewed(cid, questions[cid], result, early):
                return "reject"
        elif key in checks:
            cid = checks[key]
            given = part_views._assignment({**state, "built": built}, cid)
            report = result.get("output") or {}
            if cid in paired and report != part_views.verified_pair({**given, "pairedReview": paired[cid]}):
                raise part_views._missing(cid)
            report, findings = part_views.received_report(cid, given, report)
            reviewed = {**report, **findings, "binding": given["sheet"]["binding"]}
            built[cid] = {**built[cid], "viewReview": reviewed}
            if not findings["passed"]:
                if (key in repairs and not patches and (built[cid].get("checks") or {}).get("ok") is True
                        and any(item["fix"] == "shape" for item in findings["faults"])
                        and any(not sources and other not in built for other, sources in needs.items())
                        and (state.get("viewRetries") or {}).get(cid, 0) < gates.context().policy()["maxRework"]):
                    return "repair"
                # A valid mismatch goes to the local repair gate. It unlocks no consumer of this model.
                return "reject" if state.get("planWorkers") == "reviewAll" else False
        else:
            for row in module_plan.member_results([jobs[key]], [result]):
                cid, part = row["key"], row.get("output") or {}
                part_views.checked_mesh(cid, part)
                if key in repair_ids or key in settled:
                    if cid in revisions or (key in repair_ids and cid != repair_ids[key]):
                        raise part_views._missing(cid)
                    # No consumer can use this draft yet. Let wait_parts apply its usual
                    # technical, contact and palette checks before replacing the rejected GLB.
                    revisions[cid] = row
                    continue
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

    gates.wait_plan(schedule, done, make, receive, whole=True, **({"repairs": repairs} if repairs else {}),
                    **({"settled": settled} if settled else {}))
    # Completion order varies with worker latency. Present the approved plan order to the next gate.
    return ({cid: built[cid] for cid in needs if cid in built},
            {cid: patches[cid] for cid in needs if cid in patches})


def review_batch(state, built, batch, queue, synchronized, comparisons):
    """Coalesce intermediate shared finishes on previously approved leaves during automatic shape repair.

    A pending part already has its new checked GLB, but no verdict. Never use it as a prerequisite.
    As soon as a wave leaves a pending GLB alone, inspect it alongside the active jobs. If no more
    repairs are needed, the graph flushes the remainder before it can assemble anything.
    """
    pending = state.get("deferredViews") or {}
    current = list(dict.fromkeys([*batch, *built, *pending]))
    if not pending and not synchronized:
        return current, {}
    previous = state.get("built") or {}
    for cid, baseline in pending.items():
        prior = previous[cid]
        if (prior["sha256"] != baseline["modelSha256"] or prior.get("viewReview")
                or baseline["componentId"] != cid):
            raise part_views._missing(cid)
        if cid not in built:
            comparisons[cid] = baseline
        elif built[cid].get("geometrySourceSha256") == prior["sha256"]:
            comparisons[cid] = {**baseline, "modelSha256": built[cid]["sha256"]}
    jobs = state.get("workQueue") or {}
    # The first wave of a whole-assembly decision has not yet checkpointed a
    # workQueue. Its dispatched stages are already explicit in buildFromByPart.
    first_wave = (state.get("buildFromByPart") or {}) if state.get("reviewRevisions") and not jobs else {}
    if not batch or plan._asked_for(state) or state.get("context") or state.get("repaint"):
        return current, {}
    shape_wave = any((jobs.get(cid) or {}).get("stage") == "shape" or first_wave.get(cid) == "shape"
                     for cid in batch)
    # A pending explicit geometry edit remains mandatory. Reviewing a temporary
    # repaint here could replace that request with a material-only correction.
    # Keep its proof pending until the scheduled build actually returns.
    waiting = {cid for cid, job in queue.items()
               if job.get("stage") == "shape" and job.get("request") and not job.get("fitInputs")
               and cid in comparisons and cid not in batch}
    if not shape_wave and not waiting:
        return current, {}
    prerequisites = {dep for sources in part_views._needs(state).values() for dep in sources}
    waiting -= prerequisites
    eligible = (synchronized - set(batch) - set(jobs) - set(queue) - prerequisites) if shape_wave else set()
    later = {}
    for cid in current:
        if cid in waiting and cid in pending and cid not in built:
            later[cid] = comparisons.pop(cid)
            continue
        if cid not in comparisons or (cid not in eligible and not (cid in waiting and cid in synchronized)):
            continue
        prior, new = previous[cid], built[cid]
        if (new.get("geometrySourceSha256") != prior["sha256"] or new.get("viewReview")
                or (new.get("checks") or {}).get("ok") is not True
                or (prior.get("checks") or {}).get("ok") is not True
                or (cid not in waiting and (state.get("assemblyFindings") or {}).get(cid))
                or (state.get("viewRequests") or {}).get(cid) or (state.get("meshComparisons") or {}).get(cid)
                or (cid not in pending and (prior.get("viewReview") or {}).get("passed") is not True)):
            continue
        later[cid] = comparisons.pop(cid)
    return [cid for cid in current if cid not in later], later


def remaining(state, built, before_sync, comparisons=None):
    """Invalidate downstream geometry on structural changes. Hold fit checks until a repaint passes."""
    needs = part_views._needs(state)
    changed = {cid for cid, digest in before_sync.items() if built[cid]["sha256"] != digest}
    repaint = {}
    for cid in changed:
        pair = (comparisons or {}).get(cid)
        part = built[cid]
        if (pair and pair["componentId"] == cid and pair["previousSha256"] == before_sync[cid]
                and pair["modelSha256"] == part["sha256"] and part.get("geometrySourceSha256") == before_sync[cid]
                and (part.get("checks") or {}).get("ok") is True):
            repaint[cid] = before_sync[cid]
    stale = dependencies.affected(needs, changed - repaint.keys())
    for cid in list(built):
        if any(dep in stale for dep in needs[cid]):
            del built[cid]
    queue = {cid: {"stage": "shape", "request": None} for cid in needs if cid not in built}
    # This is the same provisional fit job as an assembly-level material correction. Only
    # _reuse_fit may retire it, after every corresponding camera check has actually passed.
    causes = {}
    for source in needs:
        if source in repaint and source in built:
            for cid in dependencies.affected(needs, [source]) - {source}:
                if cid in built:
                    causes.setdefault(cid, {})[source] = repaint[source]
    for cid in needs:
        if cid in causes:
            queue[cid] = {**part_views._dependent(), "fitInputs": causes[cid]}
    reviewed = [cid for cid in needs if cid in built and built[cid].get("viewReview")]
    return queue, reviewed
