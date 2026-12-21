"""Offline game delivery. Compare rendered derivatives under the same constraints."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from .deliver import resolve_budget
from .delivery_audit import audit_delivery
from .engine_lods import build_engine_lods
from .game_bundle import bundle_engines, bundle_project
from .geometry_repair import repair_glb_geometry
from .local_reconstruction import reconstruct, reference_inputs
from .model_quality import evaluate_model
from .i18n import tr
from .store import Problem, Store, file_digest


_WEIGHTS = dict(structure=30, detail=25, surface=15, texture=15, material=5, engine=10)
_LIMITS = dict(structure=0.8, detail=2.0, surface=2.0, texture=3.0, material=0.5, engine=0.0)


def _score(scores):
    valid = [k for k in _WEIGHTS if scores.get(k) is not None]
    if not valid:
        return None
    return round(sum(_WEIGHTS[k] * scores[k] for k in valid) / sum(_WEIGHTS[k] for k in valid), 3)


def _decision(current, best):
    """Keep the incumbent if evidence is lost, an individual guard fails, or gain is noise."""
    if best is None:
        return True, "first_valid"
    # Before publishing an asset the decomposition is still a proposal. Two
    # resolutions can expose different joints. Compare fully inspected solids
    # with the same cameras, retaining the original checks on every metric.
    partition = (current.get("surfaceFit") or {}).get("partition", {})
    verified_split = (
        current["method"] == "part_hull"
        and partition.get("applied")
        and [c["name"] for c in partition.get("components", ())] == current["parts"]
        and best["method"] in ("visual_hull", "part_hull")
        and len(current["parts"]) > 1
    )
    if current["method"] == "part_hull" and not verified_split:
        return False, "unverified_partition"
    if not verified_split and (current["method"] != best["method"] or current["parts"] != best["parts"]):
        return False, "changed_structure"
    if current["topOrientation"] != best["topOrientation"] or current["topFlip"] != best["topFlip"]:
        return False, "changed_registration"
    for key, val in best["scores"].items():
        new = current["scores"][key]
        if (val is None) != (new is None):
            return False, f"incomparable_{key}"
        if val is not None and new < val - _LIMITS[key]:
            return False, f"regressed_{key}"
    for key, val in best["perViewIoU"].items():
        if current["perViewIoU"].get(key, 0) < val - 1:
            return False, f"regressed_{key}"
    if current["score"] <= best["score"] + 0.02:
        return False, "no_measured_gain"
    return True, "improved"


def _proposal(index, best, resolution):
    if index == 1:
        return "baseline", resolution, {}
    local = (best or {}).get("regions", [])
    if best and best["method"] == "component_loft":
        if index == 2:
            return "visibility_fusion", resolution, dict(fusion=True, regions=local)
        # Test the second projection independently from the reconstructed relief.
        # If fusion won, also check whether the extra tessellation was warranted.
        return "detail_only", resolution, dict(fusion=False, regions=local if best["pass"] == 1 else [])
    if index == 2:
        return "restore_corners", resolution, dict(regions=local, partition=True)
    finer = min(192, resolution + max(8, resolution // 4))
    if finer == resolution:
        finer = round(resolution * 0.875)
    return "resample", finer, dict(regions=local, resolve_supports=True, partition=True)


def _render(path, delivery, refs, budget, out, root, *, require_views=True):
    result = evaluate_model(path, delivery, budget=budget, output_dir=out, **refs)
    if require_views and set(refs["masks"]) - set(result["views"]):
        raise Problem(422, tr("候选未能完成全部输入视角的复核。{warnings}", warnings=" ".join(result["warnings"])))
    for group in result["renders"].values():
        for name, value in group.items():
            group[name] = Path(value).relative_to(root).as_posix()
    return result


def _format_scale_defects(sp: dict) -> str:
    metrics = sp.get("metrics") or {}
    items = []
    for node in metrics.get("nonUnitNodes") or []:
        name = node.get("name") or "Node"
        parts = []
        sc = node.get("scale")
        if sc is not None and any(abs(float(v) - 1.0) > 1e-3 for v in sc):
            parts.append(f"scale={sc}")
        det = node.get("det")
        if det is not None and float(det) <= 0.0:
            parts.append(f"det={det}")
        shear = node.get("shear")
        if shear is not None and float(shear) > 1e-3:
            parts.append(f"shear={shear}")
        items.append(f"{name}({', '.join(parts) or 'non-unit transform'})")
    return "; ".join(items) if items else "non-unit scale/shear/negative determinant"


def _format_topology_defects(tm: dict) -> str:
    items = []
    for part in tm.get("parts") or []:
        issues = []
        if part.get("nonManifoldEdges"):
            issues.append(f"{part['nonManifoldEdges']} non-manifold edge(s)")
        if part.get("duplicateFaces"):
            issues.append(f"{part['duplicateFaces']} duplicate face(s)")
        if part.get("interiorFaces"):
            issues.append(f"{part['interiorFaces']} interior face(s)")
        if issues:
            items.append(f"{part.get('name') or 'Mesh'}({', '.join(issues)})")
    if items:
        return "; ".join(items)
    fallback = []
    if tm.get("nonManifoldEdges"):
        fallback.append(f"{tm['nonManifoldEdges']} non-manifold edge(s)")
    if tm.get("duplicateFaces"):
        fallback.append(f"{tm['duplicateFaces']} duplicate face(s)")
    if tm.get("interiorFaces"):
        fallback.append(f"{tm['interiorFaces']} interior face(s)")
    return ", ".join(fallback)


def _pivots_match(orig_nodes: list[dict], rep_nodes: list[dict]) -> bool:
    if len(orig_nodes) != len(rep_nodes):
        return False
    for a, b in zip(orig_nodes, rep_nodes):
        if a["name"] != b["name"]:
            return False
        pa, pb = a["pivot"], b["pivot"]
        if len(pa) != len(pb) or any(abs(float(x) - float(y)) > 1e-5 for x, y in zip(pa, pb)):
            return False
    return True


def _has_blocking_geometry_defect(report: dict) -> bool:
    """Return True if `report` has any geometry defect that `_check_geometry` would refuse."""
    if report["triangles"] <= 0 or report["degenerateTriangles"]:
        return True
    sp = (report.get("scalePivots") or {}).get("metrics") or {}
    if sp.get("nonUnitNodes") or sp.get("anyNegativeDet"):
        return True
    tm = (report.get("topology") or {}).get("metrics") or {}
    if tm.get("duplicateFaces") or tm.get("interiorFaces") or tm.get("nonManifoldEdges"):
        return True
    return False


def _check_geometry(report, original):
    tm = (report.get("topology") or {}).get("metrics") or {}
    if report["triangles"] <= 0 or report["degenerateTriangles"] or report["zeroAreaTexturedUVs"]:
        deg_parts = [
            f"{p.get('name') or 'Mesh'}({p['degenerateFaces']} degenerate face(s))"
            for p in (tm.get("parts") or [])
            if p.get("degenerateFaces")
        ]
        detail = "; ".join(deg_parts) if deg_parts else (
            f"degenerateTriangles={report['degenerateTriangles']}, zeroAreaTexturedUVs={report['zeroAreaTexturedUVs']}"
        )
        raise Problem(422, tr("交付网格存在退化三角面或无效贴图 UV：{detail}", detail=detail))
    if report["surfaceMaterials"].get("invalidMapCount"):
        raise Problem(422, tr("交付网格的材质贴图无法读取"))
    sp = report.get("scalePivots") or {}
    if sp.get("metrics", {}).get("nonUnitNodes") or sp.get("metrics", {}).get("anyNegativeDet"):
        detail = _format_scale_defects(sp)
        raise Problem(422, tr("交付网格节点存在无法自动修复的非单位缩放、错切或负缩放：{detail}", detail=detail))
    if tm.get("duplicateFaces") or tm.get("interiorFaces") or tm.get("nonManifoldEdges"):
        detail = _format_topology_defects(tm)
        raise Problem(422, tr("交付网格仍存在无法安全修复的几何缺陷：{detail}", detail=detail))
    if not _pivots_match(original["nodes"], report["nodes"]):
        raise Problem(422, tr("交付网格的部件名称或轴心已改变"))
    for name, value in original["perViewIoU"].items():
        if report["perViewIoU"].get(name, 0) < value - 2:
            raise Problem(422, tr("{name} 视角减面后轮廓损失超过 2 个百分点，请提高预算", name=name))


def _write_joints(game, joints, delivery, warnings):
    """joints.json beside colliders.json, only for an asset with joints. Its names are the delivered nodes:
    _check_geometry and the LOD read-back keep every LOD's node names and pivots equal to the master's."""
    if not joints:
        return []
    from .joints import package

    nodes = {n["name"] for n in delivery["nodes"]}
    if missing := sorted(({r["name"] for r in joints} | {r["parent"] for r in joints if r.get("parent")}) - nodes):
        raise Problem(422, tr("关节引用了交付模型中没有的部件：{parts}", parts=', '.join(missing)))
    shipped = package(joints)
    (game / "joints.json").write_text(json.dumps({
        "version": 1,
        "space": "glTF world, +Y up, right-handed, metres. Angles in degrees, right-hand rule about axis.",
        "joints": shipped,
    }, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    if unverified := [r["name"] for r in shipped if r.get("verified") is False]:
        warnings.append(tr("关节 {joints} 的运动未能检查（部件不闭合或超时），已按声明范围交付并标记为未验证。", joints=', '.join(unverified)))
    if narrowed := [r["name"] for r in shipped if "declaredRange" in r]:
        warnings.append(tr("关节 {joints} 按无碰撞范围交付，声明范围记在 declaredRange。", joints=', '.join(narrowed)))
    return shipped


def _run_candidate(scratch, directory, index, best, budget, resolution, reference, options):
    strategy, density, refine = _proposal(index, best, resolution)
    # Held-out evidence is not even supplied to the reconstruction/selection loop.
    if "reviewed" in options:
        from .component_build import build_reviewed

        result = build_reviewed(
            scratch, directory, options["reviewed"], reference, density,
            material_plan=options.get("material_plan"),
        )
        strategy = "independent_components"
    else:
        result = reconstruct(
            scratch, resolution=density, _reference=(reference, None), _refine=refine, **options
        )
    path = Path(result["path"])
    audit = result["audit"]
    if audit["method"] == "part_hull":
        strategy = "part_hull" if index < 3 else "part_hull_resample"
    original = audit["delivery"]
    stats = result["stats"]
    if not original or stats.get("isWatertight") is False:
        raise Problem(422, tr("母版未通过静态网格检查"))
    work = scratch.root / f"level-{index}"
    repair = {"repaired": False, "path": str(path), "repairs": [], "notices": []}
    if _has_blocking_geometry_defect(original):
        repaired_tmp = scratch.root / f"repaired-{index}.glb"
        repair = repair_glb_geometry(path, repaired_tmp)
    lod_source = Path(repair["path"]) if repair["repaired"] else path
    engine = build_engine_lods(lod_source, work, budget=budget)
    refs = dict(
        masks=reference,
        top_orientation=stats.get("topOrientation", "y_horiz"),
        flip_top=audit.get("topFlip", [False, False]),
    )
    game = work / "lod0.glb"
    delivery = audit_delivery(game, **refs)
    _check_geometry(delivery, original)
    visual = _render(game, delivery, refs, budget, directory / f"pass-{index}", directory)
    row = {
        "pass": index,
        "strategy": strategy,
        "method": audit["method"],
        "resolution": None if audit["exact"] else density,
        "topOrientation": refs["top_orientation"],
        "topFlip": refs["flip_top"],
        "parts": [node["name"] for node in delivery["nodes"]],
        "scores": visual["scores"],
        "score": _score(visual["scores"]),
        "perViewIoU": delivery["perViewIoU"],
        "triangles": delivery["triangles"],
        "masterTriangles": original["triangles"],
        "regions": visual["regions"][:12],
        "surfaceEvidence": stats.get("surfaceEvidence"),
        "surfaceFit": stats.get("surfaceFit"),
        "unseenColor": {
            key: stats[key]
            for key in (
                "inferredColorAreaPct",
                "noEvidenceAreaPct",
                "peerInferredAreaPct",
                "peerColorSources",
            )
            if key in stats
        },
        "quality": visual,
        "repairs": repair["repairs"],
        "warnings": list(
            dict.fromkeys(
                [tr("母版 · {warning}", warning=warning) for warning in result["warnings"]]
                + repair["notices"]
                + engine["warnings"]
                + ["LOD0 · " + text for text in delivery["warnings"] + visual["warnings"]]
            )
        ),
    }
    row["accepted"], row["reason"] = _decision(row, best)
    return row, (path, work, refs, engine, result)


def _summary(row):
    summary = {
        key: row[key]
        for key in ("pass", "strategy", "method", "accepted", "reason", "score", "scores", "triangles")
        if key in row
    }
    if "parts" in row:
        summary["meshCount"] = len(row["parts"])
    return summary


def build_game_asset(
    store: Store,
    *,
    name=None,
    asset_id=None,
    source_glb_path=None,
    views=None,
    ref_4view_path=None,
    component_set_id=None,
    component_assets=None,
    max_passes=3,
    budget=None,
    platform=None,
    category=None,
    resolution=96,
    target_length=None,
    method="auto",
    inspect_depth=False,
    joints=None,
    expected_credits: int | None = None,
    material_plan: dict[str, Any] | None = None,
):
    """Use scratch storage for all candidates. Publish a single revision and a portable receipt.

    joints are checked records (core_daemon/joints.py). Without them an asset_id brings its stored ones.
    """
    if type(max_passes) is not int or not 1 <= max_passes <= 3:
        raise Problem(422, tr("max_passes 需要 1 至 3 的整数"))
    if sum(v is not None for v in (asset_id, source_glb_path, views, ref_4view_path, component_set_id)) != 1:
        raise Problem(422, tr("请选择一种输入，组件参考集、资产 ID、本地 GLB、四视图或正交视图"))
    if budget is None or category is not None:
        policy = resolve_budget(category, platform)
        if budget is None:
            budget = policy["maxTriangles"]
    else:
        policy = {"platform": platform, "category": None, "maxTriangles": budget}
    if type(budget) is not int or not 1 <= budget <= 2000000:
        raise Problem(422, tr("budget 需要 1 至 2000000 的整数"))
    if type(resolution) is not int or not 32 <= resolution <= 192:
        raise Problem(422, tr("resolution 需为 32 到 192 的整数"))
    from contextlib import ExitStack

    from . import paid_export

    gate_asset_ids: list[str] = []
    if asset_id is not None:
        store.check_asset_access(asset_id)
        gate_asset_ids.append(asset_id)
        if joints is None:
            joints = store.joints(asset_id)
    if isinstance(component_assets, dict):
        for spec in component_assets.values():
            if isinstance(spec, dict) and spec.get("asset_id"):
                gate_asset_ids.append(str(spec["asset_id"]))
    export_auth = paid_export.authorize_export(
        store,
        target="game_asset",
        asset_ids=gate_asset_ids,
        expected_credits=expected_credits,
    )
    if joints and (component_set_id is not None or (source_glb_path is None and asset_id is None)):
        raise Problem(422, tr("关节只能随已有 GLB 交付，重建会改变部件"))
    if source_glb_path is not None or asset_id is not None:
        max_passes = 1
    masks, iso = reference_inputs(ref_4view_path, views)
    if component_assets is not None and component_set_id is None:
        raise Problem(422, tr("component_assets 需要同时指定 component_set_id"))
    if component_set_id is not None:
        from .component_build import reviewed_inputs, bind_component_assets

        if target_length is not None or method != "auto":
            raise Problem(422, tr("请在 component_views 设置整体尺寸与各件 method"))
        reviewed, masks = reviewed_inputs(store, component_set_id)
        if component_assets is not None:
            bind_component_assets(store, reviewed, component_assets)
        opts = {"reviewed": reviewed, "material_plan": material_plan}
        max_passes = 1
    else:
        opts = None
    dest = store.exports / "game_assets" / uuid4().hex
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tmp = stack.enter_context(TemporaryDirectory(dir=store.stage))
        if asset_id is not None:
            source_glb_path = stack.enter_context(store.open_asset_path(asset_id))
        if opts is None:
            opts = dict(
                source_glb_path=source_glb_path,
                views=views,
                ref_4view_path=ref_4view_path,
                target_length=target_length,
                method=method,
                material_plan=material_plan,
            )
        scratch = Store(Path(tmp) / "candidates")
        folder = Path(tmp) / "receipt"
        folder.mkdir()
        chosen = best = None
        passes = []
        for idx in range(1, max_passes + 1):
            try:
                row, candidate = _run_candidate(scratch, folder, idx, best, budget, resolution, masks, opts)
            except (Problem, ValueError) as exc:
                if isinstance(exc, Problem) and exc.status != 422:
                    raise
                if component_set_id is not None or (
                    idx == 1
                    and (not masks or method not in ("auto", "visual_hull", "component_loft", "part_hull"))
                ):
                    raise
                strategy = _proposal(idx, best, resolution)[0]
                passes.append({"pass": idx, "strategy": strategy, "accepted": False, "reason": str(exc)})
                continue
            passes.append(row)
            if row["accepted"]:
                best, chosen = row, candidate
        if not chosen:
            raise Problem(
                422,
                tr("没有通过交付检查的版本。{reasons}", reasons=" / ".join(dict.fromkeys(p["reason"] for p in passes))),
                extra={"passes": passes},
            )
        source, game, refs, engine, result = chosen
        licence = export_auth.licence
        licence_until = export_auth.licence_until
        account_code = export_auth.account_code
        perpetual_months = 0 if export_auth.contains_paid else export_auth.perpetual_after_months
        licence_fields = export_auth.manifest_fields()
        licence_line = export_auth.report_line()
        master = folder / "master.glb"
        shutil.copyfile(source, master)
        export_auth.stamp_glb_file(master, asset_id=asset_id or "")
        game.rename(folder / "game")
        game = folder / "game"
        for level in engine["lods"]:
            export_auth.stamp_glb_file(game / level["file"], asset_id=asset_id or "")
        delivery = audit_delivery(game / "lod0.glb", iso_mask=iso, **refs)
        details = result["audit"]["delivery"]
        if iso is not None:
            details = audit_delivery(master, iso_mask=iso, **refs)
        # Many independent full-density meshes may exceed the CPU preview
        # budget. The master still undergoes the geometry audit above. LOD0
        # always requires all construction views, including for assemblies.
        master_views = _render(
            master, details, refs, budget, folder / "master", folder, require_views=component_set_id is None
        )
        warnings = list(
            dict.fromkeys(best["warnings"] + [tr("母版 · {warning}", warning=warning) for warning in master_views["warnings"]])
        )
        if len(passes) > 1 and any("score" not in item for item in passes):
            warnings.append(tr("有候选未通过生成或交付检查，详见逐轮记录。"))
        lods = engine["lods"]
        for level in lods:
            path = game / level["file"]
            level["sha256"] = file_digest(path)
            check = delivery if not level["level"] else audit_delivery(path, **refs)
            if (
                check["meshCount"] != delivery["meshCount"]
                or check["zeroAreaTexturedUVs"]
                or check["degenerateTriangles"]
            ):
                raise Problem(422, tr("{file} 未通过几何与贴图回读", file=level['file']))
            level.update(
                perViewIoU=check["perViewIoU"],
                meshCount=check["meshCount"],
                uvStretch=check["uvStretch"],
                warnings=check["warnings"],
            )
            if level["level"] and check["warnings"]:
                warnings.append(
                    tr("LOD{level} 有 {n} 条复核提示，请查看 lods 中的 warnings。", level=level['level'], n=len(check['warnings']))
                )
        shipped = _write_joints(game, joints, delivery, warnings)
        bundle_project(game, folder / "godot.zip", licence=licence, licence_until=licence_until, account_code=account_code, perpetual_after_months=perpetual_months)
        from .lod_review import review_lods
        warnings.extend(review_lods(game, lods))
        engine_package = None
        if engine["editorCompatible"]:
            if bundle_engines(game, folder / "engines.zip", licence=licence, licence_until=licence_until, account_code=account_code, perpetual_after_months=perpetual_months):
                engine_package = "engines.zip"
            else:
                warnings.append(tr("缺少 Unity 或 Unreal 导入脚本，未打包这两款引擎的装配工具。"))
        else:
            warnings.append(
                tr("Unity 与 Unreal 装配脚本要求 GLB 内嵌资源、每个独立平移节点独占一个网格，"
                "名称仅含英文字母、数字或下划线且唯一，不以数字开头。本次仅打包 Godot 工程。")
            )
        orbits = {}
        if component_set_id is not None or inspect_depth:
            from .quality_render import assembly_views, simplified_depth_conflicts

            for level in lods:
                index = level["level"]
                try:
                    if index:
                        hits = simplified_depth_conflicts(game / level["file"])
                    else:
                        hits = {}
                        orbits = assembly_views(game / level["file"], folder / "assembly", conflicts=hits)
                except ValueError as exc:
                    warnings.append(tr("LOD{index} 装配斜视预览不可用，请用引擎复核。{exc}", index=index, exc=exc))
                    continue
                level["depthConflicts"] = hits
                if hits:
                    warning = tr("LOD{index} 在 {views} 有异色表面深度重合，请检查共面闪烁。", index=index, views=', '.join(hits))
                    level["warnings"].append(warning)
                    warnings.append(warning)
        report = {
            "schemaVersion": 1,
            **licence_fields,
            "licenceNotice": licence_line,
            "assemblyRenders": orbits,
            "componentSetId": component_set_id,
            "componentModels": result["audit"].get("componentModels", []),
            "placementChecks": result["audit"].get("placementChecks", []),
            "contactChecks": result["audit"].get("contactChecks"),
            "engineBundle": engine_package,
            "selectedPass": best["pass"],
            "scores": best["scores"],
            "scoring": {
                "weights": _WEIGHTS,
                "maxDrop": _LIMITS,
                "target": "lod0",
                "heldOutUsedForSelection": False,
                "constraints": [
                    tr("六维按可用证据加权，不代表真实还原率。"),
                    tr("材质分仅检查参数和贴图绑定。"),
                    tr("引擎分只检查 LOD0 面数、退化面和 UV。其它档位逐项看 withinBudget。"),
                ],
            },
            "budget": budget,
            "platform": policy["platform"],
            "category": policy["category"],
            "passes": passes,
            "master": {
                "sha256": file_digest(master),
                "exact": result["audit"]["exact"],
                "quality": master_views,
                "audit": details,
            },
            "delivery": delivery,
            "lods": lods,
            "colliderCount": len(engine["colliders"]),
            "components": result["audit"].get("components", []),
            "repairs": best.get("repairs", []),
            "warnings": warnings,
            "unobservedViews": result["audit"].get("unobservedViews"),
        }
        (folder / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
        )
        folder.rename(dest)
        try:
            asset = store.import_path(
                dest / "game/lod0.glb",
                source="local",
                parent_id=asset_id,
                name=str(name or tr("游戏资产")).strip().removesuffix(".glb") + ".glb",
                category="scene_prop",
                operation=dict(
                    kind="build_game_asset",
                    componentSetId=component_set_id,
                    selectedPass=best["pass"],
                    scores=best["scores"],
                    report=str(dest / "report.json"),
                    reportSha256=file_digest(dest / "report.json"),
                    masterSha256=report["master"]["sha256"],
                ),
                tags=["引擎交付"],
            )
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        if joints:
            store.set_joints(asset["id"], joints)
    return dict(
        asset=asset,
        componentSetId=component_set_id,
        componentModels=[
            {
                **model,
                "sheetPath": str(dest / model["sheetPath"]),
                "masterPath": str(dest / model["masterPath"]),
                "inspectionPath": str(dest / model["inspectionPath"]) if model.get("inspectionPath") else None,
                "inspectionRenders": {
                    view: {key: str(dest / path) for key, path in files.items()}
                    for view, files in model.get("inspectionRenders", {}).items()
                },
            }
            for model in report["componentModels"]
        ],
        placementChecks=report["placementChecks"],
        contactChecks=report["contactChecks"],
        assemblyRenders={
            v: {k: str(dest / path) for k, path in files.items()} for v, files in orbits.items()
        },
        path=str(dest / "game/lod0.glb"),
        masterPath=str(dest / "master.glb"),
        bundlePath=str(dest / "godot.zip"),
        engineBundlePath=str(dest / engine_package) if engine_package else None,
        reportPath=str(dest / "report.json"),
        projectPath=str(dest / "game/project.godot"),
        colliderPath=str(dest / "game/colliders.json"),
        colliderCount=report["colliderCount"],
        joints=shipped,
        jointsPath=str(dest / "game/joints.json") if shipped else None,
        lods=lods,
        budget=budget,
        method=best["method"],
        selectedPass=best["pass"],
        passes=[_summary(p) for p in passes],
        scores=best["scores"],
        regions=best["regions"][:5],
        heldOut=delivery["heldOut"],
        renders={
            v: {k: str(dest / path) for k, path in files.items()}
            for v, files in best["quality"]["renders"].items()
        },
        structure=delivery["structure"],
        components=report["components"],
        uvStretch=delivery["uvStretch"],
        repairs=report["repairs"],
        warnings=warnings,
    )
