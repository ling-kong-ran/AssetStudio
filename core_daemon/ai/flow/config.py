"""Library-wide media preferences. Browser login is shared by the local OS user.

The workflow service owns job scheduling, retries and spend. This module has
no generation endpoint or queue. The only asynchronous action here is login.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from ...store import Store
from ...workflow.records import Records
from . import browser


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    imageSource: str = Field(default="auto", min_length=1, max_length=160)
    videoSource: Literal["auto", "google_flow", "off"] = "auto"
    _connected: bool = PrivateAttr(False)
    _image_session: bool = PrivateAttr(False)
    _agent_if_offline: bool = PrivateAttr(False)

    @model_validator(mode="before")
    @classmethod
    def upgrade(cls, value):
        if isinstance(value, dict) and "creditLimit" in value:
            value = dict(value)
            # Old libraries may have a saved per-clip ceiling. Do not change channel selections.
            old_limit = value.pop("creditLimit")
            if type(old_limit) is not int or not 0 <= old_limit <= 1000:
                raise ValueError("invalid legacy setting")
        if isinstance(value, dict) and ("images" in value or "videos" in value):
            value = dict(value)
            for old, new, fallback in (("images", "imageSource", "configured"), ("videos", "videoSource", "off")):
                enabled = value.pop(old, False)
                if type(enabled) is not bool or new in value:
                    raise ValueError("ambiguous media settings")
                value[new] = "google_flow" if enabled else fallback
        return value

    @property
    def images(self):
        return self.imageSource == "google_flow" or (self.imageSource == "auto" and (self._connected or self._image_session))

    @property
    def agent_images(self) -> bool:
        # Libraries with an enabled API but no global selection keep that choice
        # until a Flow profile exists or the person explicitly chooses Auto.
        return self.imageSource == "agent" or (self._agent_if_offline and not self.images)

    @property
    def videos(self):
        return self.videoSource == "google_flow" or (self.videoSource == "auto" and self._connected)

    imageModel: Literal["auto", "nano-banana-3", "nano-banana-2.1", "nano-banana-2-lite"] = "auto"
    videoModel: Literal["veo-3.1-lite", "omni"] = "veo-3.1-lite"


KEY = "media.google_flow.v1"
LOGIN = "media.google_flow.login.v1"
_lock = threading.Lock()
_active: dict[Path, threading.Event] = {}


def preferences(store: Store | None) -> Preferences:
    if not store or not getattr(store, "root", None):
        return Preferences()
    records = Records(store) if (Path(store.root) / "workflows.db").exists() else None
    saved = records.get_setting(KEY, {}) if records else {}
    cfg = Preferences.model_validate(saved)
    cfg._connected = bool(records and records.get_setting(KEY + ".connected", False))
    # A library has its own settings, but the dedicated browser belongs to the OS user.
    # A profile is only a reason to try. Receipt.run_browser verifies the live account
    # before sending any prompt or references. Do not enable video in a new library.
    if cfg.imageSource == "auto" and not cfg._connected:
        state = records.get_setting(LOGIN, {}).get("state") if records else None
        cfg._image_session = state == "ready" or browser.profile_root().is_dir()
        cfg._agent_if_offline = bool(state) or saved.get("imageSource") == "auto"
    return cfg


def forget_image_source(store: Store, provider_id: str) -> None:
    """A deleted channel cannot stay the selected image source; go back to the default selection."""
    if not (Path(store.root) / "workflows.db").exists():
        return
    records = Records(store)
    cfg = Preferences.model_validate(records.get_setting(KEY, {}))
    if cfg.imageSource == provider_id:
        records.put_setting(KEY, {**cfg.model_dump(), "imageSource": Preferences().imageSource})


def _write_login(records: Records, state: str, identity: str | None = None):
    records.put_setting(LOGIN, {"state": state, "at": time.time(), "account": identity})


def _run_login(store: Store, stop: threading.Event, interactive: bool, resume: bool = False) -> None:
    records = Records(store)
    try:
        if interactive:
            identity = browser.login(stop, lambda state: _write_login(records, state),
                                     **({"resume": True} if resume else {}))
        else:
            with browser.session() as context:
                page = browser.lobby(context, check=browser.until(stop))
                identity = browser.account_fingerprint(page)
        if not identity:
            raise browser.FlowError("account_unverified")
        if interactive:
            records.default_setting(KEY, Preferences().model_dump())
            records.put_setting(KEY + ".connected", True)
        _write_login(records, "ready", identity)
    except browser.FlowError as exc:
        _write_login(records, exc.code)
    except Exception:  # noqa: BLE001 - never log browser exceptions containing sign-in URLs
        _write_login(records, "browser_unavailable")
    finally:
        with _lock:
            _active.pop(store.root, None)


def image_choices(store):
    from ..channels import list_ai_providers
    return [{"id": p["id"], "name": p["shortName"]} for p in list_ai_providers(store)["providers"]
            if p["capability"] == "image" and p["configured"]]


def status(store: Store) -> dict:
    state = Records(store).get_setting(LOGIN, {})
    with _lock:
        pending = store.root in _active
    code = state.get("state", "unchecked")
    if not pending and code in {"checking", "opening", "reopening", "stopped"}:
        code = "unchecked"
    return {
        "provider": "google_flow",
        "settings": preferences(store).model_dump(),
        "imageChoices": image_choices(store),
        "flowConnected": bool(Records(store).get_setting(KEY + ".connected", False)),
        "configured": Records(store).get_setting(KEY) is not None,
        "state": code,
        "checking": pending,
        "checkedAt": state.get("at"),
    }


def resume_login(store: Store) -> None:
    """Reconnect an existing manual sign-in on startup. Never open a browser window automatically."""
    if Records(store).get_setting(LOGIN, {}).get("state") in ("login_window", "reopening"):
        connect(store, interactive=True, resume=True)


def connect(store: Store, *, interactive: bool, resume: bool = False) -> dict:
    with _lock:
        if store.root not in _active:
            stop = _active[store.root] = threading.Event()
            if not resume:
                _write_login(Records(store), "opening" if interactive else "checking")
            thread = threading.Thread(
                target=_run_login, args=(store, stop, interactive, resume), name="flow-signin", daemon=True
            )
            thread.start()
    return status(store)


def close(store: Store) -> None:
    with _lock:
        if (stop := _active.get(store.root)) is not None:
            stop.set()


def router_for(store: Store) -> APIRouter:
    routes = APIRouter(prefix="/workflow/media/google-flow")

    @routes.get("")
    def get():
        return status(store)

    @routes.put("")
    def configure(body: Preferences):
        from ...store import Problem
        from ...i18n import tr
        if body.imageSource not in {"auto", "configured", "agent", "google_flow",
                                    *(p["id"] for p in image_choices(store))}:
            if body.imageSource != preferences(store).imageSource:
                raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
        Records(store).put_setting(KEY, body.model_dump())
        return status(store)

    @routes.post("/login")
    def login():
        return connect(store, interactive=True)

    @routes.post("/check")
    def check():
        return connect(store, interactive=False)

    return routes
