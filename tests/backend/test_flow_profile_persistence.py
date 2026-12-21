"""Opt-in native profile checks. No Google account or external network is used.

Always isolate the test in pytest's empty profile. The in-memory page models a
site that recognizes a persistent first-party marker. The profile driver never
reads site storage, transports a login secret or talks to a media service.
"""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from core_daemon.flow_media import browser

pytestmark = pytest.mark.skipif(
    os.environ.get("ASSET_STUDIO_TEST_FLOW_PROFILE") != "1",
    reason="Requires a local Playwright-compatible system browser",
)
SITE = "https://assetstudio-session.invalid"


def _visit(ctx, path):
    def respond(route):
        if route.request.url == SITE + "/start":
            route.fulfill(content_type="text/html", body="""<!doctype html><body><script>
                localStorage.setItem("test", "ok");
                document.cookie = "marker=preserved; Max-Age=300; Path=/; Secure; SameSite=Strict";
                document.body.innerText="setup";
            </script></body>""")
        elif route.request.url == SITE + "/status":
            route.fulfill(content_type="text/html", body="""<!doctype html><body><script>
                document.body.innerText = (localStorage.getItem("test") === "ok" &&
                  document.cookie.includes("marker=preserved")) ? "remembered" : "unknown";
            </script></body>""")
        else:
            route.abort()

    ctx.route("**/*", respond)
    page = ctx.new_page()
    page.goto(SITE + path)
    return page.locator("body").inner_text()


def _worker(root):
    # Complete one normal authentication-equivalent profile flush.
    with browser.session(root=root) as ctx:
        assert _visit(ctx, "/start") == "setup"
    # Simulate a sudden local-service crash during a subsequent operation.
    with browser.session(root=root) as ctx:
        assert _visit(ctx, "/status") == "remembered"
        os._exit(41)


def test_restart_and_abrupt_worker_exit(tmp_path):
    pytest.importorskip("playwright.sync_api")
    root = tmp_path / "dedicated"
    assert not root.exists()
    repo = Path(__file__).resolve().parents[2]
    # Execute in a subprocess so an intentionally interrupted context cannot
    # reach a running daemon, the test harness, or a real application profile.
    script = "import runpy,sys,pathlib; ns=runpy.run_path(sys.argv[1]); ns['_worker'](pathlib.Path(sys.argv[2]))"
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve()), str(root)],
        cwd=repo, timeout=90, check=False,
    )
    assert result.returncode == 41
    # OS locks release at process teardown. The browser driver may need a
    # moment to drain its pipe and finish closing the orphaned child.
    for attempt in range(5):
        try:
            with browser.session(root=root) as ctx:
                assert _visit(ctx, "/status") == "remembered"
                break
        except browser.FlowError as error:
            if error.code not in {"profile_busy", "browser_unavailable"} or attempt == 4:
                raise
            time.sleep(0.5)
    with browser.session(root=tmp_path / "clean") as ctx:
        assert _visit(ctx, "/status") == "unknown"
