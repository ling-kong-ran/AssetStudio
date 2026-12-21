"""Fit each reviewed reference independently and publish a single assembled game asset."""

from __future__ import annotations

import shutil

import numpy as np

from .component_assembly import assemble_components
from .component_contacts import inspect_contacts
from .component_inspection import inspect_component
from .component_sheets import WORKFLOW, _folder, load_set, verify_origin, verify_review
from .delivery_audit import audit_delivery
from .local_reconstruction import reconstruct, reference_inputs
from .i18n import tr
from .store import Problem, file_digest


def reviewed_inputs(store, ident):
    data = load_set(store, ident)
    folder = _folder(store, ident)
    if data.get("missingComponents") or data.get("planChanges"):
        raise Problem(422, tr("原图清单尚未完成。请检查 missingComponents 和 planChanges，补齐组件或说明重新划分的依据"))
    if data["stage"] != "review" or not data["components"] or data["count"] != len(data["components"]):
        raise Problem(422, tr("组件四视图未就绪，先处理 component_views 返回的缺项或错误"))
    if data.get("workflow") != WORKFLOW:
        raise Problem(409, tr("历史组件参考集仅供查阅，请用原图和图像模型重新生成各件四视图"))
    source = folder / "source.png"
    if file_digest(source) != data["sourceSha256"]:
        raise Problem(409, tr("整机输入已变化，请重新准备组件图"))
    independent = {row["id"]: row for row in data["components"] if "mirrorOf" not in row and "instanceOf" not in row}
    for item in data["components"]:
        if "mirrorOf" in item or "instanceOf" in item:
            donor_id = item.get("mirrorOf") or item.get("instanceOf")
            expected_src = "mirror" if "mirrorOf" in item else "instance"
            donor = independent.get(donor_id)
            if not donor or item["source"] != expected_src or item["sheetSha256"] != donor["sheetSha256"]:
                raise Problem(409, tr("镜像引用与生成图不一致"))
        else:
            verify_origin(item, data["sourceSha256"], store=store)
            if verify_review(item, item.get("review")).get("accept") is False:
                raise Problem(422, tr("{id} 已退回，须重新生成且核对后才可建模", id=item["id"]))
        if "sizeYUp" not in item or "centerYUp" not in item:
            raise Problem(422, tr("请用 component_views 修订 {id} 的 center_y_up、size_y_up", id=item["id"]))
        ref = folder / "parts" / (item.get("mirrorOf") or item.get("instanceOf") or item["id"]) / "sheet.png"
        if not ref.is_file() or file_digest(ref) != item["sheetSha256"]:
            raise Problem(409, tr("{id} 四视图已变化，请通过 component_views 修订后重新检查", id=item["id"]))
        item["sheetPath"] = str(ref)
    # All four source quadrants are available to the planning agent. The
    # isometric view must never be advertised as independent test evidence.
    masks = reference_inputs(source, None)[0] if data["inputKind"] == "sheet" else {}
    return data, masks


def bind_component_assets(store, data, bindings):
    """Map a precision rebuild from the library onto a reviewed part, retaining its reference."""
    independent = {v["id"]: v for v in data["components"] if "mirrorOf" not in v and "instanceOf" not in v}
    if not isinstance(bindings, dict) or not bindings or set(bindings) - independent.keys():
        raise Problem(422, tr("component_assets 需按已审核的独立组件 id 指定资产"))
    for key, value in bindings.items():
        if isinstance(value, str):
            value = {"asset_id": value}
        if (
            not isinstance(value, dict)
            or set(value) - {"asset_id", "nodes", "preserve_nodes"}
            or type(value.get("preserve_nodes", False)) is not bool
            or not isinstance(value.get("asset_id"), str)
        ):
            raise Problem(422, tr("每项需指定 asset_id，可选 nodes 数组和布尔值 preserve_nodes"))
        nodes = value.get("nodes", [])
        if "nodes" in value and (
            not isinstance(nodes, list)
            or not nodes
            or len(nodes) > 1024
            or not all(isinstance(n, str) and n for n in nodes)
            or len(nodes) != len(set(nodes))
        ):
            raise Problem(422, tr("nodes 需提供非空、互不重复的网格节点名称"))
        aid = value["asset_id"]
        independent[key]["precisionSource"] = {
            "assetId": aid,
            "nodes": nodes,
            "preserveNodes": value.get("preserve_nodes", False),
            "path": store.asset_path(aid),
            "sha256": store.asset(aid)["sha256"],
        }


def _rebuild(scratch, item, source, path, density, *, material_plan=None):
    method = item["method"]
    length = max(item["sizeYUp"])
    if "precisionSource" in item:
        override = item["precisionSource"]
        if file_digest(override["path"]) != override["sha256"]:
            raise Problem(409, tr("精修源模型已被修改"))
        part = {
            "id": item["id"],
            "path": override["path"],
            "sourceNodes": override["nodes"],
            "preserveNodes": override.get("preserveNodes", False),
            "prefixNodes": False,
            "centerYUp": [0, item["sizeYUp"][1] / 2, 0],
            "sizeYUp": item["sizeYUp"],
        }
        info = assemble_components([part], path)
        refs, _ = reference_inputs(source, None)
        check = audit_delivery(path, masks=refs, top_orientation="y_horiz")
        stats = {k: v for k, v in override.items() if k != "path"}
        stats.update(sourceSizeYUp=info["components"][0]["sourceSizeYUp"], warnings=info["warnings"])
        if part["preserveNodes"]:
            stats["sourceNodes"] = info["components"][0]["nodes"]
        return "component_asset", check, stats
    mat_plan = item.get("materialPlan") or material_plan
    if method == "axial":
        from .axial_sheet import reconstruct_axial

        stats = reconstruct_axial(
            source,
            path,
            resolution=density,
            target_length=length,
            metallic=mat_plan.get("metallic") if isinstance(mat_plan, dict) else None,
            roughness=mat_plan.get("roughness") if isinstance(mat_plan, dict) else None,
        )
        refs, _ = reference_inputs(source, None)
        check = audit_delivery(path, masks=refs, top_orientation="y_horiz")
        return method, check, stats
    # The drawn views were prepared before geometry, and may be hallucinated
    # or corrected. Their iso tile is excluded from the independent scores.
    references, _ = reference_inputs(source, None)
    model = reconstruct(
        scratch,
        ref_4view_path=source,
        target_length=length,
        resolution=density,
        method=method,
        material_plan=mat_plan,
        _reference=(references, None),
        _refine={"detail": True, "fusion": True, "independent": True},
    )
    shutil.copyfile(model["path"], path)
    if model["stats"].get("isWatertight") is False:
        raise Problem(422, tr("局部组件没有闭合"))
    return model["audit"]["method"], model["audit"]["delivery"], {}


def _assembly_checks(items):
    """Return measurable AABB gaps. Contact is not implied by overlapping bounds."""
    if len(items) < 2:
        return []
    boxes = np.asarray([item["centerYUp"] for item in items])
    size = np.asarray([item["sizeYUp"] for item in items])
    lower, upper = boxes - size / 2, boxes + size / 2
    gap = np.linalg.norm(np.maximum(0, np.maximum(lower[:, None] - upper, lower - upper[:, None])), axis=2)
    np.fill_diagonal(gap, np.inf)
    result = []
    for i, row in enumerate(gap):
        j = int(np.argmin(row))
        result.append({"id": items[i]["id"], "nearest": items[j]["id"], "gapM": round(float(row[j]), 6)})
    return result


def build_reviewed(scratch, folder, data, masks, density, *, material_plan=None):
    root = folder / "components"
    root.mkdir()
    instances, files, models = [], {}, {}
    warnings = [tr("各件按已审核的四视图单独重建。整机各视角可能参与拆件，未计入独立留出评分。")]
    for item in data["components"]:
        key = item["id"]
        ref = item.get("mirrorOf") or item.get("instanceOf") or key
        if ref == key:
            component = root / key
            component.mkdir()
            sheet = component / "sheet.png"
            shutil.copyfile(item["sheetPath"], sheet)
            if file_digest(sheet) != item["sheetSha256"]:
                raise Problem(409, tr("组件图在重建过程中发生变化"))
            path = component / "master.glb"
            try:
                method, report, fit = _rebuild(scratch, item, sheet, path, density, material_plan=material_plan)
            except (ValueError, Problem) as exc:
                raise Problem(422, tr("组件 {key} 无法重建，请单独修订该件。{reason}", key=key, reason=exc)) from exc
            if report["degenerateTriangles"] or report["zeroAreaTexturedUVs"] or not report["triangles"]:
                raise Problem(422, tr("组件 {key} 包含异常三角面或无效 UV，请修订该件", key=key))
            if (report.get("meanSilhouetteIoU") or 0) < 75:
                warnings.append(tr("{key} 的单件轮廓偏差较大，建议替换参考或调整建模方法。", key=key))
            files[key] = path
            warnings.extend(f"{key} · {warning}" for warning in fit.get("warnings", []))
            models[key] = {
                "id": key,
                "label": item["label"],
                "method": method,
                "source": item["source"],
                "sheetPath": sheet.relative_to(folder).as_posix(),
                "sheetSha256": item["sheetSha256"],
                "masterPath": path.relative_to(folder).as_posix(),
                "masterSha256": file_digest(path),
                "triangles": report["triangles"],
                "sheetIoU": report["perViewIoU"],
                "referenceCheck": item["check"],
                "generation": item["generation"],
                "sheetReview": item["review"],
                "fit": fit,
            }
            if item.get("views"):
                models[key]["viewSources"] = item["views"]
            inspection = inspect_component(folder, path, item)
            models[key].update(inspection)
            warnings.extend(f"{key} · {warning}" for warning in inspection["inspectionWarnings"])
            for view, row in inspection.get("clayRadialCounts", {}).items():
                if row["status"] != "match":
                    warnings.append(tr("{key} · {view} 环形阵列预期 {expected} 个，白模{message}", key=key, view=view, expected=row["expected"], message=row["message"]))
            warnings.extend(f"{key} · {warning}" for warning in item["warnings"])
        keep = models[ref]["fit"].get("preserveNodes", False)
        raw_placements = item.get("placements") if ref == key and isinstance(item.get("placements"), list) and item.get("placements") else None
        if raw_placements:
            for idx, pl in enumerate(raw_placements):
                pid = str(pl.get("id") or (key if idx == 0 else f"{key}_{idx + 1}"))
                pl_fields = {
                    "centerYUp": pl.get("centerYUp") or pl.get("center_y_up") or item["centerYUp"],
                    "sizeYUp": pl.get("sizeYUp") or pl.get("size_y_up") or item["sizeYUp"],
                }
                piv = pl.get("pivotYUp") if "pivotYUp" in pl else pl.get("pivot_y_up", item.get("pivotYUp"))
                if piv is not None:
                    pl_fields["pivotYUp"] = piv
                rot_y = pl.get("rotationYDeg") if "rotationYDeg" in pl else pl.get("rotation_y_deg", 0.0)
                if rot_y:
                    pl_fields["rotationYDeg"] = float(rot_y)
                mirror_x = bool(pl.get("mirrorX") if "mirrorX" in pl else pl.get("mirror_x", False))
                instances.append((item, ref, dict(id=pid, path=files[ref], mirrorX=mirror_x, preserveNodes=keep, **pl_fields)))
        else:
            placement = {field: item[field] for field in ("centerYUp", "sizeYUp", "pivotYUp", "rotationYDeg") if field in item}
            instances.append((item, ref, dict(id=key, path=files[ref], mirrorX=("mirrorOf" in item), preserveNodes=keep, **placement)))
    output = scratch.root / "assembly.glb"
    instance_specs = [entry[2] for entry in instances]
    assembled = assemble_components(instance_specs, output)
    warnings.extend(assembled.get("warnings", []))
    for component, (item, ref, spec) in zip(assembled["components"], instances):
        fit = models[ref]["fit"]
        if fit.get("preserveNodes"):
            originals = {row["name"]: row["sourceName"] for row in fit["sourceNodes"]}
            for node in component["nodes"]:
                node["sourceName"] = originals[node["sourceName"]]
        component.update(
            label=item["label"],
            referenceId=ref,
            pivotMode="source_nodes" if fit.get("preserveNodes")
            else "agent" if "pivotYUp" in spec else "bounds_center",
        )
    gaps = _assembly_checks(instance_specs)
    contacts = inspect_contacts(output, 0.002 * data["targetLength"])
    if len(contacts["groups"]) > 1:
        warnings.append(
            tr("整机存在彼此分离的组件组，请核对连接或有意留空的位置。")
            + " / ".join(", ".join(group) for group in contacts["groups"])
        )
    for connection in gaps:
        if connection["gapM"] > 0.003 * data["targetLength"]:
            warnings.append(
                tr("{id} 与最近组件的包围盒相隔 {gap} 米，请核对位置。", id=connection["id"], gap=connection["gapM"])
            )
    flip = data.get("topFlip", [False, False])
    expected = [node["name"] for part in assembled["components"] for node in part["nodes"]]
    check = audit_delivery(
        output,
        masks=masks,
        expected_parts=expected,
        top_orientation="y_horiz",
        flip_top=flip,
    )
    if (
        check["meshCount"] != len(expected)
        or check["structure"]["missingParts"]
        or check["degenerateTriangles"]
        or check["zeroAreaTexturedUVs"]
    ):
        raise Problem(422, tr("装配后节点、三角面或 UV 回读不符合预期"))
    audit = {
        "method": "component_sheets",
        "delivery": check,
        "components": assembled["components"],
        "exact": False,
        "topFlip": flip,
        "componentSetId": data["id"],
        "componentModels": list(models.values()),
        "placementChecks": gaps,
        "contactChecks": contacts,
        "unobservedViews": ["back", "bottom", "left"]
        if masks
        else ["front", "right", "top", "back", "bottom", "left"],
    }
    return {"path": str(output), "audit": audit, "warnings": warnings, "stats": {"topOrientation": "y_horiz"}}
