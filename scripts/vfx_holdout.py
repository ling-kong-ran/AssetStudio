"""Score the first returned design, never select the best alternative after seeing the rubric."""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_daemon import planner, vfx_design, vfx_raster

SUITE = ROOT / "tests/fixtures/vfx_holdout_v1.json"
SHA = "b19d7ad8ec8b64107cf105fae89dae136c2367fd2ee927d95a20c42678c060a2"


def layer_matches(layer, requirement):
    params = layer["nodes"][0]["params"]
    if not layer["visible"] or not params["count"] or not params["opacity"]:
        return False
    return all(
        (params[key] if key == "count" else layer[key])
        in (expected if isinstance(expected, list) else [expected])
        for key, expected in requirement.items()
    )


def match_requirements(layers, requirements):
    # Maximum bipartite matching. A generic requirement must not consume
    # the only layer that can satisfy a more specific one.
    matched = {}

    def assign(i, seen):
        for j, layer in enumerate(layers):
            if j in seen or not layer_matches(layer, requirements[i]):
                continue
            seen.add(j)
            if j not in matched or assign(matched[j], seen):
                matched[j] = i
                return True
        return False

    for i in range(len(requirements)):
        assign(i, set())
    return set(matched.values())


def score(plan, expected):
    graph = plan["graph"]
    technical = vfx_raster.review(graph)
    visible = [l for l in graph["layers"] if l["id"] not in technical["missing"]]
    requirements = expected["requirements"]
    hits = match_requirements(visible, requirements)
    values = {
        **graph["design"],
        "noParticles": not any(
            l["visible"] and vfx_design.particle(l) for l in graph["layers"]
        ),
        "color": plan["color"].lower(),
    }
    checks = {
        k: values.get(k) == (v.lower() if k == "color" else v)
        for k, v in expected.items()
        if k != "requirements"
    }
    ok = (
        technical["visiblePixels"] >= 15
        and technical["changes"]
        and not technical["missing"]
    )
    return dict(
        constraints=checks,
        matched=sorted(hits),
        required=len(requirements),
        technical=bool(ok),
        complete=bool(ok and len(hits) == len(requirements) and all(checks.values())),
    )


def suite(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    if path.resolve() == SUITE.resolve() and digest != SHA:
        raise ValueError("留出集已更改，请为新题集建立独立版本")
    rows = json.loads(data)
    if len({r["id"] for r in rows}) != len(rows) or not rows:
        raise ValueError("题目需要唯一编号")
    return digest, rows


def run(path, out, workers, responses):
    """Evaluate archived, explicit inputs only. This tool never invokes the product planner."""
    digest, rows = suite(path)
    out.mkdir(exist_ok=True, parents=True)
    supplied = json.loads(responses.read_text("utf8"))
    if not isinstance(supplied, list) or len(supplied) != len(rows):
        raise ValueError("外部回答数量和题集不一致")

    def attempt(pair):
        index, case = pair
        t = time.monotonic()
        row = dict(
            id=case["id"],
            planner="failed",
            complete=False,
            required=len(case["expect"]["requirements"]),
            constraints={k: False for k in case["expect"] if k != "requirements"},
        )
        try:
            record = supplied[index - 1]
            if "graph" in record:
                plan = {**record, "graph": planner.validate_vfx_graph_input(record["graph"])}
            else:
                plan = vfx_design.compose_ai(case["prompt"], "auto", "auto", lambda _: record)
            row["planner"] = "external"
            row.update(score(plan, case["expect"]))
            (out / f"{index:02d}.json").write_text(
                json.dumps(
                    {
                        k: plan[k]
                        for k in ("name", "kind", "color", "graph", "category")
                    },
                    ensure_ascii=False,
                ),
                "utf8",
            )
        except (
            planner.PlannerError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
        ) as exc:
            row["error"] = getattr(exc, "user_message", str(exc))[:120]
        row["seconds"] = round(time.monotonic() - t, 2)
        print(row["id"], row["planner"], row["seconds"], flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(attempt, enumerate(rows, 1)))
    valid = [r for r in results if r["planner"] == "external"]
    summary = dict(
        mode="external",
        total=len(rows),
        returned=len(valid),
        failed=sum(r["planner"] == "failed" for r in results),
        complete=sum(r["complete"] for r in valid),
        technical=sum(r.get("technical", False) for r in valid),
        requirements=[
            sum(len(r.get("matched", [])) for r in valid),
            sum(r["required"] for r in results),
        ],
        constraints=[
            sum(sum(r["constraints"].values()) for r in valid),
            sum(len(r["constraints"]) for r in results),
        ],
    )
    report = dict(suite=digest, summary=summary, results=results)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", type=Path, default=SUITE)
    ap.add_argument("--workers", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--responses", required=True,
        type=Path,
        help="Replay an independent model's JSON responses, in suite order",
    )
    args = ap.parse_args()
    run(args.suite, args.out or ROOT / ".review" / "holdout-external", args.workers, args.responses)
