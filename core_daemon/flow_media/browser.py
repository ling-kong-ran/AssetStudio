"""One private browser profile per OS user. Only interactive sign-in is visible.

The browser owns and persists the session. No storage-state dumps, cookies,
network traces, passwords or tokens are read or exported by the application.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from ..store import user_config_dir

FLOW_HOME = "https://flow.google.com/"
# Fixed Google-owned destination. The native browser goes straight to the account chooser,
# even when the public Flow homepage is showing a localized marketing page.
LOGIN_URL = "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Fflow.google.com%2F"
CREATE = re.compile(
    r"使用\s*Google\s*Flow\s*创[建作]|使用\s*Google\s*Flow\s*建立|Create with (?:Google )?Flow|Try (?:Google )?Flow",
    re.IGNORECASE,
)
NEW = re.compile(r"(?:新建|创建|新增|新)\s*(?:项目|專案)|new project|create project", re.IGNORECASE)
SIGN_IN = re.compile(r"^(?:sign in(?: with google)?|log in|登录|登入|使用 Google 账号登录)$", re.IGNORECASE)
ACCOUNT = re.compile(r"Google (?:Account|账号|帳戶)|Google-Konto|Compte Google", re.IGNORECASE)
EMAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[a-z]{2,}", re.IGNORECASE)


class FlowError(Exception):
    """Only this code and a bounded, non-sensitive retry hint may leave the driver."""

    def __init__(self, code: str, *, retry: bool = False):
        super().__init__(code)
        self.code = code
        self.retry = retry


def profile_root() -> Path:
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "AssetStudio" / "GoogleFlow"
    return user_config_dir() / "GoogleFlow"


@contextmanager
def exclusive(root: Path):
    """Share a crash-safe profile lock across daemon processes and asset libraries."""
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    path = root / "profile.lock"
    with path.open("a+b") as f:
        if not path.stat().st_size:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise FlowError("profile_busy", retry=True) from exc
        # Closing the file handle also releases the OS lock after a crash.
        yield


def flow_page(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return (
            parts.scheme == "https"
            and parts.port in (None, 443)
            and parts.username is None
            and parts.password is None
            and (
                parts.hostname == "flow.google.com"
                or (
                    parts.hostname == "labs.google"
                    and re.match(r"^/fx/(?:[a-zA-Z-]+/)?tools/flow(?:/|$)", parts.path)
                )
            )
        )
    except ValueError:
        return False


def _installed_browser() -> tuple[str, Path]:
    if sys.platform == "win32":
        for name, suffix in (
            ("msedge", "Microsoft/Edge/Application/msedge.exe"),
            ("chrome", "Google/Chrome/Application/chrome.exe"),
        ):
            for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
                if os.environ.get(k) and (exe := Path(os.environ[k]) / suffix).is_file():
                    return name, exe
    elif sys.platform == "darwin":
        for channel, app in (("chrome", "Google Chrome"), ("msedge", "Microsoft Edge")):
            for base in (Path("/Applications"), Path.home() / "Applications"):
                exe = base / f"{app}.app/Contents/MacOS/{app}"
                if exe.is_file():
                    return channel, exe
    else:
        for channel, name in (("chrome", "google-chrome"), ("chrome", "google-chrome-stable"),
                              ("msedge", "microsoft-edge"), ("msedge", "microsoft-edge-stable")):
            if exe := shutil.which(name):
                return channel, Path(exe)
    raise FlowError("browser_missing")


def _installed_channel() -> str:
    return _installed_browser()[0]


def _alive(pid: int) -> bool:
    """Check only process lifetime for a sign-in interrupted by a studio restart."""
    if not 0 < pid <= 2**31-1:
        return False
    if sys.platform == "win32":
        from ctypes import WinDLL, wintypes
        kernel = WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE only
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _process_start_time(pid: int) -> int | None:
    """Return an OS-specific process creation stamp to guard against PID reuse."""
    if not 0 < pid <= 2**31 - 1:
        return None
    if sys.platform == "win32":
        from ctypes import WinDLL, byref, wintypes
        kernel = WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = (
            wintypes.HANDLE,
            wintypes.LPFILETIME,
            wintypes.LPFILETIME,
            wintypes.LPFILETIME,
            wintypes.LPFILETIME,
        )
        kernel.GetProcessTimes.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            created, exited, kernel_t, user_t = (wintypes.FILETIME() for _ in range(4))
            if not kernel.GetProcessTimes(handle, byref(created), byref(exited), byref(kernel_t), byref(user_t)):
                return None
            return (int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    if sys.platform.startswith("linux"):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text("ascii")
            fields = stat.rsplit(")", 1)[1].split()
            return int(fields[19])
        except (OSError, IndexError, ValueError):
            return None
    return None


def _parse_pid_marker(raw: str) -> tuple[int, int | None] | None:
    text = raw.strip()
    if not text:
        return None
    if ":" in text:
        pid_s, stamp_s = text.split(":", 1)
        return int(pid_s), int(stamp_s)
    return int(text), None


def _native_open(root: Path) -> bool:
    marker = root / "login.pid"
    try:
        parsed = _parse_pid_marker(marker.read_text("ascii"))
    except (ValueError, OSError):
        return False
    if parsed is None:
        return False
    pid, expected_stamp = parsed
    if not _alive(pid):
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    if expected_stamp is not None:
        actual_stamp = _process_start_time(pid)
        if actual_stamp is not None and actual_stamp != expected_stamp:
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                pass
            return False
    return True


def _sign_in(root: Path, stop, status, resume: bool):
    """Only an ordinary browser and the person interact with the Google sign-in UI."""
    with exclusive(root):
        marker = root / "login.pid"
        proc = None
        if not resume and not _native_open(root):
            channel, exe = _installed_browser()
            profile = root / channel
            profile.mkdir(mode=0o700, exist_ok=True)
            # No browser driver, debugger, cookie access or injected code during sign-in.
            try:
                proc = subprocess.Popen(
                    [str(exe), f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                     "--disable-background-mode", "--new-window", LOGIN_URL],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
            except OSError as exc:
                raise FlowError("browser_unavailable") from exc
            stamp = _process_start_time(proc.pid)
            marker.write_text(f"{proc.pid}:{stamp}" if stamp is not None else str(proc.pid), encoding="ascii")
        if status:
            status("login_window")
        while (proc.poll() is None if proc else _native_open(root)):
            if stop is not None:
                if stop.wait(0.75):
                    # The browser is owned by the user. Startup continues the wait without opening a second one.
                    raise FlowError("login_window")
            else:
                time.sleep(0.75)
        marker.unlink(missing_ok=True)


@contextmanager
def session(*, root: Path | None = None):
    try:
        from playwright.sync_api import Error as BrowserError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise FlowError("driver_missing") from exc
    root = root or profile_root()
    with exclusive(root), sync_playwright() as pw:
        if _native_open(root):
            raise FlowError("profile_busy", retry=True)
        channel = _installed_channel()
        # Keep this one directory separate from WebView and personal browser profiles.
        profile = root / channel
        profile.mkdir(mode=0o700, exist_ok=True)
        try:
            context = pw.chromium.launch_persistent_context(
                user_data_dir=profile,
                channel=channel,
                headless=True,
                accept_downloads=True,
                viewport={"width": 1440, "height": 940},
                timeout=45000,
                args=["--disable-background-mode", "--no-first-run", "--no-default-browser-check"],
            )
        except BrowserError as exc:
            raise FlowError("browser_unavailable", retry=True) from exc
        try:
            context.set_default_timeout(15000)
            yield context
        finally:
            try:
                context.close()
            except BrowserError:
                pass


def first_visible(locator):
    for node in locator.all()[:32]:
        if node.is_visible():
            return node
    return None


def button(page, pattern: re.Pattern):
    return first_visible(page.get_by_role("button", name=pattern)) or first_visible(
        page.get_by_role("link", name=pattern)
    )


def account_fingerprint(page) -> str | None:
    """Use only the account switcher's displayed identity. Never expose it in logs or the response."""
    if not flow_page(page.url):
        return None
    public = page.locator("[aria-label],[title],[alt]").evaluate_all(
        """nodes => nodes.flatMap(n => ['aria-label','title','alt'].map(k=>n.getAttribute(k)))
              .filter(x=>x && /@/.test(x) && /Google|account|profile|账号|帳戶/i.test(x)).slice(0,6)"""
    )
    for label in public:
        match = EMAIL.search(label)
        if match:
            return hashlib.sha256(match[0].casefold().encode()).hexdigest()
    return None


def lobby(context, *, timeout: float = 75.0, stop=None):
    """Navigate only the public site. Google handles authentication including MFA."""
    from playwright.sync_api import Error as BrowserError

    page = context.pages[0] if context.pages else context.new_page()
    try:
        page.goto(FLOW_HOME, wait_until="domcontentloaded", timeout=45000)
    except BrowserError as exc:
        raise FlowError("site_unreachable", retry=True) from exc
    deadline = time.monotonic() + timeout
    clicked = False
    while time.monotonic() < deadline:
        if stop is not None and stop.is_set():
            raise FlowError("stopped", retry=True)
        pages = [p for p in context.pages if not p.is_closed()]
        if not pages:
            raise FlowError("browser_closed", retry=True)
        page = pages[-1]
        try:
            if flow_page(page.url):
                # Flow renders the account switcher after its project grid. Wait for both.
                if account_fingerprint(page) and (
                    button(page, NEW)
                    or first_visible(page.get_by_text(NEW))
                    or first_visible(
                        page.get_by_role("tab", name=re.compile(r"^(项目|專案|Projects)$", re.IGNORECASE))
                    )
                ):
                    return page
                entry = button(page, CREATE)
                if entry and not clicked:
                    entry.click(timeout=10000)
                    clicked = True
                    continue
                if button(page, SIGN_IN):
                    raise FlowError("login_required")
            elif urlsplit(page.url).hostname == "accounts.google.com":
                raise FlowError("login_required")
            elif page.url != "about:blank":
                raise FlowError("unexpected_site")
            page.wait_for_timeout(350)
        except BrowserError:
            # Authentication redirects may replace the page while a label is being resolved.
            time.sleep(0.25)
    raise FlowError("layout_unknown")


def diagnose_lobby(page) -> dict[str, object]:
    """Read-only selector health probe for Flow's lobby. Never exposes emails, tokens or signed links."""
    url = page.url or ""
    host = urlsplit(url).hostname or ""
    on_flow = flow_page(url)
    return {
        "host": host,
        "onFlowPage": on_flow,
        "hasAccount": bool(account_fingerprint(page)) if on_flow else False,
        "hasNewProjectButton": bool(button(page, NEW) or first_visible(page.get_by_text(NEW))) if on_flow else False,
        "hasProjectsTab": bool(first_visible(
            page.get_by_role("tab", name=re.compile(r"^(项目|專案|Projects)$", re.IGNORECASE))
        )) if on_flow else False,
        "hasCreateEntry": bool(button(page, CREATE)) if on_flow else False,
        "hasSignIn": bool(button(page, SIGN_IN)) if on_flow else (host == "accounts.google.com"),
    }


def login(stop=None, status=None, *, resume=False) -> str:
    """Let Google authenticate in a native browser. Reopen only after that process exits."""
    _sign_in(profile_root(), stop, status, resume)
    if status:
        status("reopening")
    with session() as context:
        page = lobby(context, stop=stop)
        current = account_fingerprint(page)
        if not current:
            raise FlowError("account_unverified")
        return current
