"""Read-only diagnostics for Google Flow browser integration and global media routing.

Never creates projects, submits generation requests, reads cookies or prints account emails.
Run `python scripts/diagnose_flow.py` for offline environment/config checks, or pass `--live`
to open the Flow lobby in headless mode and check selector health.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_daemon import installed_browser, media
from core_daemon.ai import channels
from core_daemon.flow_media import browser, config, provider
from core_daemon.store import Problem, Store, default_root


def collect_report(store: Store | None, *, live: bool = False) -> dict:
    report: dict = {"profileRoot": str(browser.profile_root())}
    try:
        channel, exe = installed_browser.find()
        report["browser"] = {"ok": True, "channel": channel, "executable": str(exe)}
    except installed_browser.BrowserMissing as exc:
        report["browser"] = {"ok": False, "code": str(exc)}

    try:
        from playwright._impl._driver import compute_driver_executable
        node_exe, cli_js = compute_driver_executable()
        report["playwright"] = {
            "ok": Path(node_exe).is_file() and Path(cli_js).is_file(),
            "driverNode": str(node_exe),
            "driverCli": str(cli_js),
        }
    except Exception as exc:  # noqa: BLE001
        report["playwright"] = {"ok": False, "error": type(exc).__name__}

    root = browser.profile_root()
    report["loginWindowOpen"] = browser._native_open(root)
    try:
        with browser.exclusive(root):
            report["profileLockFree"] = True
    except browser.FlowError as exc:
        report["profileLockFree"] = False
        report["profileLockCode"] = exc.code

    if store is not None:
        prefs = config.preferences(store)
        image_error: str | None = None
        try:
            active_img = channels.get_active_image_config(store)
            resolved_route = media.image_route(store, allow_agent=True)
        except Problem as exc:
            active_img = None
            resolved_route = None
            image_error = exc.code or "MEDIA_SOURCE"
        report["routing"] = {
            "imageSource": prefs.imageSource,
            "videoSource": prefs.videoSource,
            "imageModel": prefs.imageModel,
            "videoModel": prefs.videoModel,
            "resolvedImageRoute": resolved_route,
            "activeImageProvider": active_img.get("id") if active_img else None,
            "imageSourceError": image_error,
            "configuredImageChoices": [c["id"] for c in config.image_choices(store)],
            "flowStatus": config.status(store)["state"],
        }

        if (store.root / "workflows.db").is_file():
            from core_daemon.workflow.records import Records
            rows = Records(store).settings_with_prefix("google-flow:")
            report["standaloneReceipts"] = {
                "total": len(rows),
                "ready": sum(1 for _, v in rows if isinstance(v, dict) and v.get("status") == "ready"),
                "unresolved": sum(1 for _, v in rows if isinstance(v, dict) and v.get("status") != "ready"),
            }
    else:
        report["routing"] = {"configured": False, "note": "Pass --data-dir or set ASSET_STUDIO_DATA_DIR"}

    if live:
        try:
            with browser.session() as ctx:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto(browser.FLOW_HOME, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(2500)
                report["liveLobby"] = browser.diagnose_lobby(page)
        except browser.FlowError as exc:
            report["liveLobby"] = {"ok": False, "code": exc.code}
        except Exception as exc:  # noqa: BLE001
            report["liveLobby"] = {"ok": False, "error": type(exc).__name__}
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=None, help="AssetStudio data root (defaults to active library)")
    ap.add_argument("--live", action="store_true", help="Open Flow lobby read-only in headless browser to verify selectors")
    ap.add_argument("--prune-receipts", action="store_true", help="Prune old standalone Flow receipts")
    args = ap.parse_args(argv)
    store: Store | None = None
    if args.data_dir is not None:
        store = Store(args.data_dir)
    else:
        try:
            store = Store(default_root())
        except RuntimeError:
            store = None
    if args.prune_receipts and store is not None:
        pruned = provider.prune_standalone_receipts(store)
        print(json.dumps({"prunedStandaloneReceipts": pruned}, ensure_ascii=False))
    print(json.dumps(collect_report(store, live=args.live), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
