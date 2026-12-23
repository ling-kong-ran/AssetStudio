import asyncio
from contextlib import asynccontextmanager
import hmac
import importlib.util
import json
import os
import re
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import Field
from starlette.concurrency import run_in_threadpool
from starlette.routing import Route

from . import mcp_workflows
from .blender import BlenderError
from .i18n import LocaleMiddleware, tr
from .mcp_compact import MCP_CLIENT_INFO, MCP_TOOL_SCOPES, McpActivityLog, SCHEMA_VERSION, create_compact_mcp
from .remote_mcp import (
    REMOTE_MCP_RECHECK_SECONDS,
    RemoteMcpManager,
    classify_client_ip,
    is_loopback_host,
    is_loopback_ip,
    update_remote_config,
)
from .store import MAX_GLB_BYTES, Problem, Store
from .request_body import RequestBody


class Command(RequestBody):
    id: str = Field(min_length=1, max_length=128)
    command: dict


class CommandLease(RequestBody):
    clientId: str = Field(min_length=1, max_length=128)
    lease: str = Field(min_length=1, max_length=128)


class Completion(CommandLease):
    result: dict


class PublishRequest(RequestBody):
    projectPath: str | None = Field(default=None, max_length=1024)
    openEngine: bool = False
    expectedCredits: int | None = Field(default=None, ge=0, le=10_000_000)
    # Another version of this model in the same project, whose place it takes.
    replaces: str | None = Field(default=None, min_length=1, max_length=128)


class AssetMetaUpdate(RequestBody):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    category: str | None = Field(default=None, max_length=40)
    tags: list[str] | None = Field(default=None, max_length=24)


class JointsUpdate(RequestBody):
    joints: dict = Field(default_factory=dict)


class AssetBatchDelete(RequestBody):
    ids: list[str] = Field(min_length=1, max_length=200)


class McpRemoteConfigUpdate(RequestBody):
    remoteEnabled: bool | None = None
    lanEnabled: bool | None = None
    rotateToken: bool = False


class McpReviewResponse(RequestBody):
    decision: Literal["approve", "reject", "option"] = "approve"
    selectedOption: str | None = Field(default=None, max_length=120)
    note: str = Field(default="", max_length=500)


class ConceptDraftApproveRequest(RequestBody):
    candidateId: str | None = Field(default=None, max_length=16)
    quality: Literal["quick", "balanced", "premium"] = "balanced"
    engine: Literal["all", "unity", "godot", "unreal"] = "all"
    articulated: bool = False
    usage: str | None = Field(default=None, max_length=500)


class ConceptDraftDeclineRequest(RequestBody):
    note: str = Field(min_length=1, max_length=1000)


class ConceptDraftAnotherRequest(RequestBody):
    notes: str | None = Field(default=None, max_length=1000)


class ConceptCheckRequest(RequestBody):
    imageBase64: str = Field(min_length=16)


class ConceptRedrawRequest(RequestBody):
    imageBase64: str | None = Field(default=None)
    sourceJobId: str | None = Field(default=None, max_length=40)
    description: str = Field(default="", max_length=1000)
    notes: str = Field(default="", max_length=1000)


_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$")
_LOCAL_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$")


def _extract_port_from_host(raw_host: str, fallback: int = 4178) -> int:
    m = re.search(r":(\d+)$", (raw_host or "").strip())
    if m:
        p = int(m.group(1))
        if 1 <= p <= 65535:
            return p
    return int(os.getenv("ASSET_STUDIO_CORE_PORT", str(fallback)) or fallback)


def build_mcp_streamable_asgi(compact_mcp, token: str, *, bind_host: str = "127.0.0.1", activity_log: McpActivityLog | None = None):
    """Wrap FastMCP Streamable HTTP ASGI handler for the main listener (local-only by default)."""
    mcp_starlette = compact_mcp.streamable_http_app()
    mcp_asgi_handler = mcp_starlette.routes[0].app  # type: ignore[attr-defined]
    main_non_loopback = not is_loopback_host(bind_host)

    class _McpStreamableASGI:
        async def __call__(self, scope, receive, send):
            headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
            client_tuple = scope.get("client")
            raw_client_ip = client_tuple[0] if isinstance(client_tuple, (tuple, list)) and client_tuple else "127.0.0.1"
            clean_ip, is_remote, source_kind = classify_client_ip(raw_client_ip)

            origin = headers.get("origin", "").strip()
            if origin and not _LOCAL_ORIGIN_RE.match(origin):
                resp = JSONResponse({"error": "Forbidden origin for MCP endpoint"}, status_code=403)
                await resp(scope, receive, send)
                return

            # Parse optional ?token=..., ?scope=..., ?turn=..., and ?project=... query parameters
            query_token = ""
            query_scope = ""
            query_turn = ""
            query_project = ""
            query_run = ""
            query_run_key = ""
            query_workdir = ""
            raw_qs = scope.get("query_string") or b""
            if raw_qs:
                qs = urllib.parse.parse_qs(raw_qs.decode("latin1"))
                query_token = (qs.get("token") or [""])[0].strip()
                query_scope = (qs.get("scope") or [""])[0].strip().lower()
                query_turn = (qs.get("turn") or [""])[0].strip()
                query_project = (qs.get("project") or [""])[0].strip()
                query_run = (qs.get("run") or [""])[0].strip().lower()
                query_run_key = (qs.get("runKey") or [""])[0].strip()
                query_workdir = (qs.get("workdir") or [""])[0].strip()[:1024]
            req_scope = (headers.get("x-assetstudio-scope", "").strip().lower() or query_scope or "all")
            if req_scope not in MCP_TOOL_SCOPES:
                req_scope = "all"
            req_turn = (headers.get("x-assetstudio-turn", "").strip() or query_turn or "")[:64]
            req_project = (headers.get("x-studio-project", "").strip() or query_project or "")[:64]

            supplied_auth = headers.get("authorization", "").strip()

            def _local_token_matches(candidate_bearer: str, candidate_raw: str = "") -> bool:
                if not token:
                    return False
                if candidate_bearer and hmac.compare_digest(
                    candidate_bearer.encode("utf-8"), ("Bearer " + token).encode("utf-8")
                ):
                    return True
                if candidate_raw and hmac.compare_digest(candidate_raw.encode("utf-8"), token.encode("utf-8")):
                    return True
                return False

            if is_remote:
                if not main_non_loopback:
                    resp = JSONResponse({"error": "Main MCP endpoint is restricted to loopback addresses"}, status_code=403)
                    await resp(scope, receive, send)
                    return
                # Explicit non-loopback host override requires the local bearer token on every route including /mcp.
                if not _local_token_matches(supplied_auth):
                    resp = JSONResponse({"error": "Missing or invalid Bearer token"}, status_code=401)
                    await resp(scope, receive, send)
                    return
            else:
                require_token = os.getenv("ASSET_STUDIO_MCP_REQUIRE_TOKEN", "0").strip() == "1"
                if supplied_auth or query_token:
                    if not _local_token_matches(supplied_auth, query_token):
                        resp = JSONResponse({"error": "Invalid MCP Authorization token"}, status_code=401)
                        await resp(scope, receive, send)
                        return
                elif require_token:
                    resp = JSONResponse({"error": "Missing MCP Authorization token"}, status_code=401)
                    await resp(scope, receive, send)
                    return

            from .projects import use_project

            method = str(scope.get("method") or "").upper()
            session_id = headers.get("mcp-session-id", "").strip()
            user_agent = headers.get("user-agent", "").strip()
            client_name = ""
            client_version = ""
            if req_turn:
                from . import agent_cli

                t_snap = agent_cli.get_live_turn(req_turn)
                if t_snap and t_snap.get("label"):
                    client_name = str(t_snap["label"])

            # Peek small POST JSON-RPC bodies to capture `initialize` clientInfo (Antigravity, Claude Code, Cursor, etc.).
            forward_receive = receive
            if method == "POST":
                chunks: list[bytes] = []
                total_len = 0
                more_body = True
                while more_body and total_len < 65536:
                    msg = await receive()
                    if msg.get("type") != "http.request":
                        break
                    chunk = msg.get("body", b"") or b""
                    if chunk:
                        chunks.append(chunk)
                        total_len += len(chunk)
                    more_body = bool(msg.get("more_body", False))
                raw_body = b"".join(chunks)
                if not more_body and raw_body:
                    try:
                        rpc = json.loads(raw_body.decode("utf-8"))
                        if isinstance(rpc, dict) and rpc.get("method") == "initialize":
                            ci = (rpc.get("params") or {}).get("clientInfo") or {}
                            if isinstance(ci, dict):
                                if not client_name and ci.get("name"):
                                    client_name = str(ci["name"]).strip()
                                if ci.get("version"):
                                    client_version = str(ci["version"]).strip()
                    except Exception:
                        pass

                sent_buffered = False

                async def _replay_receive():
                    nonlocal sent_buffered
                    if not sent_buffered:
                        sent_buffered = True
                        return {"type": "http.request", "body": raw_body, "more_body": more_body}
                    return await receive()

                forward_receive = _replay_receive

            if activity_log is not None and method in ("POST", "GET"):
                rec = activity_log.touch_client(
                    session_id=session_id,
                    client_name=client_name,
                    client_version=client_version,
                    user_agent=user_agent,
                    client_ip=clean_ip,
                    is_remote=is_remote,
                    source=source_kind,
                    scope=req_scope,
                    turn_id=req_turn,
                    count_tool_call=False,
                )
                if not client_name and rec.get("name"):
                    client_name = str(rec["name"])
                if not client_version and rec.get("version"):
                    client_version = str(rec["version"])

            # Only a CLI this daemon started carries its key; anyone else gets the workshop entry surface.
            app_run = not is_remote and mcp_workflows.is_app_run_query(query_run, query_run_key)
            if not app_run:
                req_scope = "all"  # a scope narrows the app's own agents; the entry surface has nothing to narrow
            ctx_token = MCP_CLIENT_INFO.set({
                "mcp": True,
                "ip": clean_ip,
                "isRemote": is_remote,
                "source": source_kind,
                "scope": req_scope,
                "sessionId": session_id,
                "userAgent": user_agent,
                "clientName": client_name,
                "clientVersion": client_version,
                **({"turnId": req_turn} if req_turn else {}),
                **({"projectId": req_project} if req_project else {}),
                **({"appRun": True} if app_run else {}),
                **({"workDir": query_workdir} if app_run and query_workdir else {}),
            })
            try:
                if req_project:
                    with use_project(req_project):
                        await mcp_asgi_handler(scope, forward_receive, send)
                else:
                    await mcp_asgi_handler(scope, forward_receive, send)
            finally:
                MCP_CLIENT_INFO.reset(ctx_token)

    return _McpStreamableASGI()


def _tidy_agent_scratch(store: Store) -> None:
    """Startup housekeeping for agent working directories; a failure here must never stop the app."""
    try:
        from . import agent_cli

        agent_cli.cleanup_legacy_temp_dirs(store)
        agent_cli.sweep_stale_scratch_dirs(store)
    except Exception:
        pass


def create_app(
    store: Store,
    token: str,
    *,
    bind_host: str | None = None,
    bind_port: int | None = None,
    interface_detector: Callable[[bool], dict[str, list[str]]] | None = None,
    remote_recheck_interval: float = REMOTE_MCP_RECHECK_SECONDS,
):
    def authorize(authorization: Annotated[str | None, Header()] = None):
        supplied = (authorization or "").encode("utf-8")
        if not hmac.compare_digest(supplied, ("Bearer " + token).encode("utf-8")):
            raise Problem(401, tr("请连接已授权的本地工作区"))

    from .cloud_gateway import is_cloud_dev_mode, is_cloud_mode

    cloud_mode = is_cloud_mode()
    cloud_dev = is_cloud_dev_mode()
    effective_host = bind_host if bind_host is not None else os.getenv("ASSET_STUDIO_HOST", "127.0.0.1")
    effective_port = int(bind_port) if bind_port is not None else int(os.getenv("ASSET_STUDIO_CORE_PORT") or 4178)
    main_non_loopback = not is_loopback_host(effective_host)

    mcp_activity = McpActivityLog(maxlen=100)
    compact_mcp = create_compact_mcp(store, activity_log=mcp_activity, streamable_http_path="/mcp")
    mcp_streamable_endpoint = build_mcp_streamable_asgi(compact_mcp, token, bind_host=effective_host, activity_log=mcp_activity)
    remote_mcp = (
        None
        if cloud_mode
        else RemoteMcpManager(
            store,
            compact_mcp,
            main_host=effective_host,
            main_port=effective_port,
            recheck_interval=remote_recheck_interval,
            interface_detector=interface_detector,
        )
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with compact_mcp.session_manager.run():
            if remote_mcp is not None:
                await remote_mcp.start()
            if not cloud_mode:
                from . import skill_store
                skill_store.start_background_update_check(store)
                from .workflow import api as workflow_api
                await asyncio.to_thread(workflow_api.start, store)
                from .flow_media import config as flow_config
                await asyncio.to_thread(flow_config.resume_login, store)
                # Agent working directories moved from the system temp directory into the data directory.
                asyncio.get_running_loop().run_in_executor(None, _tidy_agent_scratch, store)
            try:
                yield
            finally:
                if not cloud_mode:
                    from .workflow import api as workflow_api
                    from .flow_media import config as flow_config
                    flow_config.close(store)
                    await asyncio.to_thread(workflow_api.stop, store)
                if remote_mcp is not None:
                    await remote_mcp.stop()

    app = FastAPI(title="AssetStudio", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.store = store
    app.state.mcp = compact_mcp
    app.state.mcp_activity = mcp_activity
    app.state.remote_mcp = remote_mcp
    app.state.bind_host = effective_host
    app.state.bind_port = effective_port
    app.router.routes.append(Route("/mcp", endpoint=mcp_streamable_endpoint, methods=["GET", "POST", "DELETE", "OPTIONS"]))
    app.router.routes.append(Route("/mcp/", endpoint=mcp_streamable_endpoint, methods=["GET", "POST", "DELETE", "OPTIONS"]))

    @app.middleware("http")
    async def loopback_guard_for_desktop_rest(request: Request, call_next):
        path = request.url.path
        if cloud_mode:
            served = _cloud_guard(path)
            if served is None:
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            request.scope["path"] = served
            request.scope["raw_path"] = served.encode("utf-8")
            return await call_next(request)
        client_host = request.client.host if request.client else "127.0.0.1"
        if not is_loopback_ip(client_host):
            if not main_non_loopback:
                return JSONResponse(
                    {"detail": "Local API is restricted to loopback addresses."},
                    status_code=403,
                )
            supplied = (request.headers.get("authorization") or "").strip().encode("utf-8")
            if not hmac.compare_digest(supplied, ("Bearer " + token).encode("utf-8")):
                return JSONResponse({"detail": tr("请连接已授权的本地工作区")}, status_code=401)
        return await call_next(request)
    origins = os.getenv(
        "ASSET_STUDIO_ALLOWED_ORIGINS",
        "http://127.0.0.1:4177,http://localhost:4177,http://127.0.0.1:5173,http://localhost:5173",
    )
    from .projects import ProjectMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins.split(","),
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Ops-Token",
            "X-Studio-Locale",
            "X-Studio-Project",
            "Mcp-Session-Id",
            "Mcp-Protocol-Version",
            "Last-Event-Id",
        ],
        expose_headers=["Mcp-Session-Id"],
    )
    app.add_middleware(ProjectMiddleware)
    app.add_middleware(LocaleMiddleware)
    auth = [Depends(authorize)]
    if importlib.util.find_spec("core_daemon.production") is not None:
        from .production import router
        app.include_router(router, dependencies=auth)
    from .presets.api import router as presets_router
    app.include_router(presets_router, dependencies=auth)
    from .vfx.api import router as effects_router
    app.include_router(effects_router, dependencies=auth)
    from .storage import router as storage_router
    app.include_router(storage_router, dependencies=auth)
    if not cloud_mode:
        from .flow_media.config import router_for as media_settings
        app.include_router(media_settings(store), dependencies=auth)

    @app.exception_handler(Problem)
    async def handle_problem(request: Request, exc: Problem):
        body: dict[str, Any] = {"detail": str(exc)}
        if getattr(exc, "code", None):
            body["code"] = exc.code
        extra = getattr(exc, "extra", None)
        if isinstance(extra, dict) and extra:
            body.update(extra)
        return JSONResponse(status_code=exc.status, content=body)

    @app.exception_handler(BlenderError)
    async def handle_blender_error(request: Request, exc: BlenderError):
        body = {"detail": exc.user_message, **({"code": exc.code} if exc.code else {})}
        return JSONResponse(status_code=exc.status, content=body)

    @app.exception_handler(RequestValidationError)
    async def handle_invalid_request(request: Request, exc: RequestValidationError):
        """A body that breaks its contract: name every offending field in one readable sentence."""
        problems: list[str] = []
        errors: list[dict[str, Any]] = []
        for err in exc.errors():
            path = [str(part) for part in err.get("loc", ()) if part not in ("body", "query", "path")]
            field = ".".join(path) or "body"
            kind = str(err.get("type") or "")
            if kind == "extra_forbidden":
                problems.append(tr("接口不认识字段 {field}", field=field))
            elif kind == "missing":
                problems.append(tr("缺少字段 {field}", field=field))
            else:
                problems.append(f"{field}: {err.get('msg')}")
            errors.append({"field": field, "type": kind, "message": str(err.get("msg") or "")})
        return JSONResponse(
            status_code=422,
            content={"detail": tr("请求不符合接口约定：{problems}", problems=tr("；", _="list separator").join(problems)),
                     "code": "REQUEST_INVALID", "errors": errors},
        )

    @app.get("/health")
    def health():
        body: dict[str, Any] = {"ok": True, "service": "assetstudio-core", "version": 1, "mcp": {"transport": "streamable-http", "path": "/mcp", "schemaVersion": SCHEMA_VERSION}}
        dev_health = getattr(app.state, "cloud_dev_health", None)
        if cloud_mode and cloud_dev and dev_health is not None:
            body["devCloud"] = dev_health()
        return body

    @app.get("/mcp/info", dependencies=auth)
    async def mcp_info(request: Request):
        raw_host = (request.headers.get("host") or "").strip()
        host = raw_host if _LOCAL_HOST_RE.match(raw_host) else "127.0.0.1:4178"
        base_url = f"http://{host}"
        endpoint = f"{base_url}/mcp"
        # What a client the user connects sees: the workshops' input-box entry, not the app's own agent tools.
        tools = [t for t in await compact_mcp.list_tools() if t.name in mcp_workflows.PUBLIC_TOOLS]
        schema_bytes = len(json.dumps([{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in tools], ensure_ascii=False))
        py_exe = sys.executable
        data_dir = str(store.root)
        is_frozen = bool(getattr(sys, "frozen", False))
        stdio_args = ["mcp", "--data-dir", data_dir] if is_frozen else ["-m", "core_daemon", "mcp", "--data-dir", data_dir]
        require_token = os.getenv("ASSET_STUDIO_MCP_REQUIRE_TOKEN", "0").strip() == "1"
        auth_headers = {"Authorization": "Bearer <ASSET_STUDIO_TOKEN>"} if require_token else None
        cursor_entry: dict[str, object] = {"url": endpoint}
        agy_entry: dict[str, object] = {"serverUrl": endpoint}
        if auth_headers:
            cursor_entry["headers"] = auth_headers
            agy_entry["headers"] = auth_headers
        claude_cmd = (
            f'claude mcp add --transport http --header "Authorization: Bearer <ASSET_STUDIO_TOKEN>" assetstudio {endpoint}'
            if require_token
            else f"claude mcp add --transport http assetstudio {endpoint}"
        )
        port = _extract_port_from_host(host, fallback=effective_port)
        if remote_mcp is not None and remote_mcp.is_started:
            await remote_mcp.sync(force_detect=True)
        remote_info = remote_mcp.status(main_port=port, refresh_interfaces=True) if remote_mcp is not None else None
        return {
            "ok": True,
            "schemaVersion": SCHEMA_VERSION,
            "transport": "streamable-http",
            "endpoint": endpoint,
            "requireToken": require_token,
            "remote": remote_info,
            "fallbackStdio": {
                "command": py_exe,
                "args": stdio_args,
            },
            "toolCount": len(tools),
            "tools": [{"name": t.name, "description": t.description} for t in tools],
            "estimatedSchemaTokens": max(1, schema_bytes // 4),
            "schemaBytes": schema_bytes,
            "activity": mcp_activity.snapshot(limit=15),
            "configs": {
                "claudeCode": claude_cmd,
                "cursor": {"mcpServers": {"assetstudio": cursor_entry}},
                "antigravity": {"mcpServers": {"assetstudio": agy_entry}},
                "stdio": {
                    "mcpServers": {
                        "assetstudio": {
                            "command": py_exe,
                            "args": stdio_args,
                        }
                    }
                },
            },
        }

    @app.get("/mcp/activity", dependencies=auth)
    def mcp_activity_endpoint(limit: int = Query(default=30, ge=1, le=100)):
        return {"ok": True, **mcp_activity.snapshot(limit=limit)}

    @app.get("/mcp/live", dependencies=auth)
    def mcp_live_endpoint(
        since: int = Query(default=0, ge=0),
        limit: int = Query(default=12, ge=1, le=50),
    ):
        return {"ok": True, **mcp_activity.live_snapshot(since_seq=since, limit=limit)}

    @app.post("/mcp/review/{review_id}/respond", dependencies=auth)
    def mcp_review_respond(review_id: str, body: McpReviewResponse):
        rec = mcp_activity.respond_review(
            review_id,
            decision=body.decision,
            selected_option=body.selectedOption,
            note=body.note,
        )
        if not rec:
            raise Problem(404, tr("未找到待审核请求：{review_id}", review_id=review_id))
        return {"ok": True, "review": rec}

    @app.get("/mcp/review-media/{batch_key}/{filename}", dependencies=auth)
    def mcp_review_media(batch_key: str, filename: str):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{4,40}", batch_key) or not re.fullmatch(r"[a-zA-Z0-9._-]{3,80}\.(png|jpg|jpeg|webp)", filename):
            raise Problem(400, tr("无效的审核预览图路径"))
        root = (store.root / "mcp_reviews" / batch_key).resolve()
        target = (root / filename).resolve()
        if root not in target.parents or not target.is_file():
            raise Problem(404, tr("审核预览图不存在"))
        ext = target.suffix.lower()
        media_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp" if ext == ".webp" else "image/png"
        return FileResponse(target, media_type=media_type)

    @app.get("/mcp/concepts", dependencies=auth)
    def concept_jobs(limit: int = Query(default=10, ge=1, le=30), project: str | None = Query(default=None, max_length=64)):
        from .single_review import recent
        return {"jobs": recent(store, limit, project=project)}

    @app.post("/mcp/concepts/{job_id}/accept", dependencies=auth)
    def concept_accept(job_id: str, revision: int = Query(ge=1, le=64)):
        from . import agent_model_jobs
        from .single_asset import accept
        accept(store, job_id, revision)
        agent_model_jobs.refresh_single(store, job_id)
        return {"ok": True}

    @app.get("/mcp/concepts/{job_id}/{variant}", dependencies=auth)
    def concept_media(job_id: str, variant: str, revision: int = Query(default=1, ge=1, le=64)):
        from .single_review import media
        path, mime = media(store, job_id, variant, revision)
        return FileResponse(path, media_type=mime, filename=variant if not mime.startswith("image/") else None)

    @app.get("/concept-drafts", dependencies=auth)
    def concept_drafts_list(
        limit: int = Query(default=20, ge=1, le=50),
        project: str | None = Query(default=None, max_length=64),
    ):
        from . import concept_drafts
        return {"drafts": concept_drafts.list_drafts(store, limit=limit, project=project)}

    @app.get("/concept-drafts/rules", dependencies=auth)
    def concept_drafts_rules():
        from . import concept_guide
        return {"rules": concept_guide.rules()}

    @app.post("/concept-drafts/check", dependencies=auth)
    async def concept_drafts_check(body: ConceptCheckRequest):
        from . import concept_drafts
        return {"ok": True, "check": await run_in_threadpool(concept_drafts.check_upload, store, image_base64=body.imageBase64)}

    @app.post("/concept-drafts/redraw", dependencies=auth)
    async def concept_drafts_redraw(body: ConceptRedrawRequest):
        from . import concept_drafts
        draft = await run_in_threadpool(
            concept_drafts.redraw_from_upload,
            store,
            image_base64=body.imageBase64,
            source_job_id=body.sourceJobId,
            description=body.description,
            notes=body.notes,
        )
        return {"ok": True, "draft": draft}

    @app.get("/concept-drafts/{draft_id}", dependencies=auth)
    def concept_draft_get(draft_id: str):
        from . import concept_drafts
        return {"draft": concept_drafts.get_draft(store, draft_id, include_paths=False)}

    @app.get("/concept-drafts/{draft_id}/candidates/{candidate_id}/image", dependencies=auth)
    def concept_draft_image(draft_id: str, candidate_id: str):
        from . import concept_drafts
        path, mime = concept_drafts.candidate_image_path(store, draft_id, candidate_id)
        return FileResponse(path, media_type=mime)

    @app.post("/concept-drafts/{draft_id}/approve", dependencies=auth)
    async def concept_draft_approve(draft_id: str, body: ConceptDraftApproveRequest | None = None):
        """User-only route: approve a concept candidate by eye and start the linked single-asset job."""
        from . import concept_drafts
        req = body or ConceptDraftApproveRequest()
        res = await run_in_threadpool(
            concept_drafts.approve,
            store,
            draft_id,
            candidate_id=req.candidateId,
            quality=req.quality,
            engine=req.engine,
            articulated=req.articulated,
            usage=req.usage,
        )
        return {"ok": True, **res}

    @app.post("/concept-drafts/{draft_id}/decline", dependencies=auth)
    def concept_draft_decline(draft_id: str, body: ConceptDraftDeclineRequest):
        """User-only route: decline the current candidates with feedback for the agent's next round."""
        from . import concept_drafts
        draft = concept_drafts.decline(store, draft_id, note=body.note)
        return {"ok": True, "draft": draft}

    @app.post("/concept-drafts/{draft_id}/another", dependencies=auth)
    async def concept_draft_another(draft_id: str, body: ConceptDraftAnotherRequest | None = None):
        """User-only route: request one additional candidate in the current round (max 4)."""
        from . import concept_drafts
        req = body or ConceptDraftAnotherRequest()
        draft = await run_in_threadpool(concept_drafts.another, store, draft_id, notes=req.notes)
        return {"ok": True, "draft": draft}

    @app.post("/mcp/config", dependencies=auth)
    async def mcp_config_update(body: McpRemoteConfigUpdate, request: Request):
        update_remote_config(
            store,
            remote_enabled=body.remoteEnabled,
            lan_enabled=body.lanEnabled,
            rotate_token=body.rotateToken,
        )
        port = _extract_port_from_host(request.headers.get("host") or "", fallback=effective_port)
        if remote_mcp is not None:
            await remote_mcp.sync(force_detect=True)
            return {"ok": True, "remote": remote_mcp.status(main_port=port)}
        return {"ok": True, "remote": None}

    @app.get("/public/catalog/metrics")
    def public_catalog_metrics():
        """Public read-only catalog counts & download endpoints for the official website."""
        from . import commercial
        return commercial.get_catalog_metrics(store)

    @app.get("/public/licence-terms")
    def public_licence_terms():
        """Plain licence terms draft (docs/LICENCE_TERMS.md) shown by the plan page."""
        import html
        from fastapi.responses import HTMLResponse

        docs_file = Path(__file__).resolve().parents[1] / "docs" / "LICENCE_TERMS.md"
        if not docs_file.is_file():
            raise Problem(500, tr("安装包缺少授权说明文件：{name}", name=docs_file.name))
        body = html.escape(docs_file.read_text(encoding="utf-8"))
        page = (
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<title>AssetStudio Licence Terms</title>"
            "<style>body{max-width:760px;margin:32px auto;padding:0 20px;font:14px/1.7 system-ui,-apple-system,sans-serif;"
            "color:#1f2328;background:#fff}pre{white-space:pre-wrap;font:inherit}</style>"
            f"</head><body><pre>{body}</pre></body></html>"
        )
        return HTMLResponse(page)

    @app.get("/projects", dependencies=auth)
    def list_projects_route(includeArchived: bool = Query(default=True)):
        from . import projects
        return projects.list_projects(store, include_archived=includeArchived)

    @app.post("/projects", dependencies=auth)
    def create_project_route(payload: dict):
        from . import projects
        proj = projects.create_project(
            store,
            name=str(payload.get("name") or ""),
            settings=payload.get("settings") if isinstance(payload.get("settings"), dict) else None,
            activate=bool(payload.get("activate")),
        )
        return {"ok": True, "project": proj}

    @app.get("/projects/{project_id}", dependencies=auth)
    def get_project_route(project_id: str):
        from . import projects
        return {"project": projects.get_project(store, project_id)}

    @app.patch("/projects/{project_id}", dependencies=auth)
    def update_project_route(project_id: str, payload: dict):
        from . import projects
        proj = projects.update_project(
            store,
            project_id,
            name=payload.get("name") if "name" in payload else None,
            settings=payload.get("settings") if "settings" in payload else None,
        )
        return {"ok": True, "project": proj}

    @app.post("/projects/{project_id}/archive", dependencies=auth)
    def archive_project_route(project_id: str):
        from . import projects
        return {"ok": True, **projects.archive_project(store, project_id)}

    @app.post("/projects/{project_id}/restore", dependencies=auth)
    def restore_project_route(project_id: str):
        from . import projects
        return {"ok": True, **projects.restore_project(store, project_id)}

    @app.post("/projects/{project_id}/activate", dependencies=auth)
    def activate_project_route(project_id: str):
        from . import projects
        proj = projects.set_active_project(store, project_id)
        return {"ok": True, "project": proj, "activeProjectId": proj["id"]}

    @app.delete("/projects/{project_id}", dependencies=auth)
    def delete_project_route(project_id: str, moveTo: str | None = Query(default=None, max_length=64)):
        from . import projects
        return projects.delete_project(store, project_id, move_to=moveTo)

    @app.post("/projects/{project_id}/delete", dependencies=auth)
    def delete_project_post_route(project_id: str, payload: dict | None = None, moveTo: str | None = Query(default=None, max_length=64)):
        from . import projects
        target = moveTo or (str((payload or {}).get("moveTo") or "").strip() or None)
        return projects.delete_project(store, project_id, move_to=target)

    @app.post("/projects/{project_id}/items", dependencies=auth)
    def move_project_items_route(project_id: str, payload: dict):
        from . import projects
        kind = str(payload.get("kind") or "").strip()
        ids = payload.get("ids") if isinstance(payload.get("ids"), list) else []
        return projects.move_items(store, project_id, kind, ids)

    @app.get("/assets", dependencies=auth)
    def assets(category: str | None = Query(default=None, max_length=40),
               tag: str | None = Query(default=None, max_length=40),
               q: str | None = Query(default=None, max_length=120),
               project: str | None = Query(default=None, max_length=64)):
        return {"assets": store.list_assets(category=category, tag=tag, query=q, project=project)}

    @app.post("/assets/batch-delete", dependencies=auth)
    def batch_delete(request: AssetBatchDelete):
        return store.delete_assets(request.ids)

    @app.post("/assets/{ident}/meta", dependencies=auth)
    @app.patch("/assets/{ident}", dependencies=auth)
    def update_meta(ident: str, request: AssetMetaUpdate):
        return store.update_asset_meta(ident, name=request.name, category=request.category, tags=request.tags)

    @app.post("/assets/{ident}/delete", dependencies=auth)
    @app.delete("/assets/{ident}", dependencies=auth)
    def remove_asset(ident: str):
        return store.delete_asset(ident)

    @app.post("/assets", dependencies=auth)
    async def upload(request: Request, name: str = Query(min_length=1, max_length=160),
                     source: Literal["local", "tripo", "meshy", "mcp"] = "local",
                     parentId: str | None = Query(default=None,max_length=128),
                     operation: str | None = Query(default=None,max_length=8192),
                     category: str | None = Query(default=None,max_length=40)):
        from .model_import import CONVERTIBLE_MODEL_EXTS, convert_model_to_glb, is_glb_magic

        ext = Path(name).suffix.lower()
        count = 0
        with tempfile.NamedTemporaryFile(dir=store.stage, suffix=ext or ".glb", delete=False) as temp:
            path = Path(temp.name)
        converted_path: Path | None = None
        try:
            with path.open("wb") as target:
                async for block in request.stream():
                    count += len(block)
                    if count > MAX_GLB_BYTES:
                        raise Problem(413, tr("模型超过 128 MiB"))
                    target.write(block)
            op = None
            if operation:
                try:
                    op = json.loads(operation)
                except ValueError:
                    op = operation
            ingest_path = path
            ingest_name = name
            if ext and ext != ".glb" and not is_glb_magic(path):
                if ext not in CONVERTIBLE_MODEL_EXTS:
                    raise Problem(
                        422,
                        tr(
                            "不支持的模型格式 {ext}，支持 GLB / GLTF / FBX / OBJ / STL / PLY / USD / USDZ / DAE / BLEND",
                            ext=ext,
                        ),
                    )
                with tempfile.NamedTemporaryFile(dir=store.stage, suffix=".glb", delete=False) as out_tmp:
                    converted_path = Path(out_tmp.name)
                await run_in_threadpool(convert_model_to_glb, path, converted_path, store=store)
                ingest_path = converted_path
                stem = Path(name).stem.strip() or "model"
                ingest_name = f"{stem}.glb"
                if op is None:
                    op = {"type": "import", "sourceFormat": ext.lstrip(".")}
            return await run_in_threadpool(store.add_staged, ingest_path, ingest_name, source, parentId, op, category)
        finally:
            path.unlink(missing_ok=True)
            if converted_path is not None:
                converted_path.unlink(missing_ok=True)

    @app.get("/assets/{ident}/masters", dependencies=auth)
    def master_info(ident: str):
        from . import model_masters
        return model_masters.describe(store,ident)

    @app.get("/assets/{ident}/masters/{tier}", dependencies=auth)
    def master_file(ident: str, tier: str):
        from . import model_masters
        return model_masters.download(store,ident,tier)

    @app.get("/assets/{ident}/file", dependencies=auth)
    def fetch(ident: str, export: bool = False, expectedCredits: int | None = Query(default=None, ge=0)):
        asset = store.asset(ident)
        if not export and not asset.get("protected"):
            path = store.asset_path(ident)
            return FileResponse(path, media_type="model/gltf-binary")
        if not export:
            data = store.read_asset_bytes(ident, purpose="viewport")
            return Response(content=data, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})
        # A copy that leaves the library goes through the single export gate and carries licence & account marks.
        from .presets import paid_export

        export_auth = paid_export.authorize_export(
            store,
            target="glb_download",
            asset_ids=[ident],
            expected_credits=expectedCredits,
        )
        data = store.read_asset_bytes(ident, purpose="internal")
        stamped = export_auth.stamp_glb_bytes(data, asset_id=ident)
        return Response(content=stamped, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})

    @app.get("/assets/{ident}/thumbnail", dependencies=auth)
    def fetch_thumbnail(ident: str):
        import re as _re
        safe = _re.sub(r"[^a-zA-Z0-9_-]", "", ident)
        if not safe:
            raise Problem(400, tr("无效的资产 ID"))
        try:
            asset = store.asset(ident)
        except Problem:
            asset = None
        if asset and asset.get("protected"):
            # Never serve content-derived thumbnails written to disk for paid assets.
            # Unmodified preset references use the public catalogue thumbnail from preset_store.
            if asset.get("storageMode") == "preset_ref" and asset.get("originPresets"):
                from .presets import store as preset_store
                data = preset_store.thumbnail(asset["originPresets"][0])
                if data:
                    media = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/webp"
                    return Response(content=data, media_type=media, headers={"Cache-Control": "max-age=3600"})
            return Response(status_code=204)
        thumbs_dir = store.root / "thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        cached = thumbs_dir / f"{safe}.png"
        if cached.is_file() and cached.stat().st_size >= 64:
            return FileResponse(cached, media_type="image/png")
        return Response(status_code=204)

    @app.post("/assets/{ident}/thumbnail", dependencies=auth)
    def save_thumbnail(ident: str, payload: dict):
        import base64 as _b64
        import re as _re
        safe = _re.sub(r"[^a-zA-Z0-9_-]", "", ident)
        if not safe:
            raise Problem(400, tr("无效的资产 ID"))
        if store.is_protected(ident):
            # Protected paid assets must not persist content-derived thumbnails on disk.
            return {"ok": True, "size": 0, "ephemeral": True}
        raw = str(payload.get("dataUrl") or "").strip()
        if "," in raw and raw.lower().startswith("data:image"):
            raw = raw.split(",", 1)[1]
        if not raw:
            raise Problem(422, tr("缺少缩略图数据"))
        try:
            img_bytes = _b64.b64decode(raw, validate=False)
        except Exception as exc:
            raise Problem(422, tr("缩略图编码无效：{exc}", exc=exc)) from exc
        if len(img_bytes) > 2 * 1024 * 1024 or len(img_bytes) < 64:
            raise Problem(422, tr("缩略图大小超出允许范围"))
        thumbs_dir = store.root / "thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        out = thumbs_dir / f"{safe}.png"
        out.write_bytes(img_bytes)
        return {"ok": True, "size": len(img_bytes)}

    @app.get("/assets/{ident}/joints", dependencies=auth)
    def asset_joints(ident: str):
        from .joints import status
        store.asset(ident)
        records = store.joints(ident)
        return {"joints": records, "status": status(records)}

    @app.post("/assets/{ident}/joints", dependencies=auth)
    def declare_joints(ident: str, body: JointsUpdate):
        from .joints import apply
        checked = apply(store, ident, body.joints)
        return {"joints": checked["joints"], "status": checked["status"]}

    @app.get("/assets/{ident}/history", dependencies=auth)
    def history(ident: str):
        return {"revisions": store.history(ident)}

    @app.post("/assets/{ident}/publish/{target}", dependencies=auth)
    def send(ident: str, target: Literal["blender", "godot", "unity", "unreal"], options: PublishRequest | None = None):
        from . import engine_projects
        from .publish import publish

        # The folder comes from the system dialog in the app: remember it, an MCP agent may use only these.
        engine_projects.approve(store, options.projectPath if options else None)
        return publish(
            store,
            ident,
            target,
            options.projectPath if options else None,
            open_engine=bool(options.openEngine) if options else False,
            expected_credits=options.expectedCredits if options else None,
            replaces=options.replaces if options else None,
        )

    @app.get("/assets/{ident}/deliveries/{target}", dependencies=auth)
    def delivered_versions(ident: str, target: Literal["blender", "godot", "unity", "unreal"],
                           projectPath: str | None = Query(default=None, max_length=1024)):
        from .publish import deliveries

        return deliveries(store, ident, target, projectPath)

    @app.post("/commands", dependencies=auth)
    def submit(request: Command):
        return store.submit(request.id, request.command)

    @app.get("/commands/next", dependencies=auth)
    def claim(clientId: str = Query(min_length=1, max_length=128),
              consumer: Literal["workspace", "provider"] = "workspace"):
        return JSONResponse({"job": store.claim(clientId, consumer=consumer)}, headers={"Cache-Control": "no-store"})

    @app.post("/commands/{ident}/renew", dependencies=auth)
    def renew(ident: str, request: CommandLease):
        return store.renew(ident, request.clientId, request.lease)

    @app.post("/commands/{ident}/complete", dependencies=auth)
    def finish(ident: str, request: Completion):
        return store.ack(ident, request.clientId, request.lease, request.result)

    @app.get("/commands/{ident}", dependencies=auth)
    def status(ident: str):
        return store.job(ident)

    # ── UI Vector Studio (Multi-Game UI Projects, Scene Graph, Tokens, Templates, Exporters) ──
    @app.get("/ui/state", dependencies=auth)
    def ui_state(projectId: str | None = Query(default=None), project: str | None = Query(default=None, max_length=64)):
        from . import ui_vector
        proj_info = ui_vector.list_projects(store, project=project)
        if projectId:
            doc = ui_vector.load_document(store, project_id=projectId)
            hist_info = ui_vector.history_status(store, project_id=doc["projectId"])
        elif proj_info["projects"]:
            doc = ui_vector.load_document(store, project_id=proj_info["activeProjectId"])
            hist_info = ui_vector.history_status(store, project_id=doc["projectId"])
        else:
            doc = None
            hist_info = {"canUndo": False, "canRedo": False, "undoDepth": 0, "redoDepth": 0}
        return {
            "ok": True,
            "document": doc,
            **proj_info,
            **hist_info,
            "templates": list(ui_vector.UI_TEMPLATES.values()),
            "themes": [
                {"id": th["id"], "name": th["name"], "desc": th["desc"], "tokens": th["tokens"]}
                for th in ui_vector.UI_THEMES.values()
            ],
            "icons": ui_vector.VECTOR_ICONS,
        }

    @app.get("/ui/projects", dependencies=auth)
    def ui_list_projects(project: str | None = Query(default=None, max_length=64)):
        from . import ui_vector
        return {"ok": True, **ui_vector.list_projects(store, project=project)}

    @app.post("/ui/projects", dependencies=auth)
    def ui_create_project(payload: dict):
        from . import ui_vector
        name = str(payload.get("name") or "").strip() or tr("新游戏 UI 套件")
        template_id = str(payload.get("templateId") or "").strip()
        theme_id = str(payload.get("themeId") or "").strip()
        if not template_id:
            raise Problem(422, tr("缺少 UI 模板 templateId（可选：{allowed}）", allowed=", ".join(ui_vector.UI_TEMPLATES)))
        if not theme_id:
            raise Problem(422, tr("缺少 UI 主题 themeId（可选：{allowed}）", allowed=", ".join(ui_vector.UI_THEMES)))
        game_tag = str(payload.get("gameTag") or "").strip()
        res = ui_vector.create_project(
            store,
            name=name,
            template_id=template_id,
            theme_id=theme_id,
            game_tag=game_tag,
        )
        return {"ok": True, **res}

    @app.post("/ui/projects/{project_id}/activate", dependencies=auth)
    def ui_activate_project(project_id: str):
        from . import ui_vector
        return {"ok": True, **ui_vector.switch_project(store, project_id)}

    @app.post("/ui/projects/{project_id}/duplicate", dependencies=auth)
    def ui_duplicate_project(project_id: str, payload: dict | None = None):
        from . import ui_vector
        new_name = str((payload or {}).get("name") or "").strip() or None
        return {"ok": True, **ui_vector.duplicate_project(store, project_id, name=new_name)}

    @app.patch("/ui/projects/{project_id}", dependencies=auth)
    def ui_rename_project(project_id: str, payload: dict):
        from . import ui_vector
        name = payload.get("name")
        game_tag = payload.get("gameTag")
        return {
            "ok": True,
            **ui_vector.rename_project(
                store,
                project_id,
                name=str(name) if name is not None else None,
                game_tag=str(game_tag) if game_tag is not None else None,
            ),
        }

    @app.delete("/ui/projects/{project_id}", dependencies=auth)
    def ui_delete_project(project_id: str):
        from . import ui_vector
        return {"ok": True, **ui_vector.delete_project(store, project_id)}

    @app.post("/ui/template", dependencies=auth)
    def ui_apply_template(payload: dict):
        from . import ui_vector
        template_id = str(payload.get("templateId") or "").strip()
        if not template_id:
            raise Problem(422, tr("缺少 UI 模板 templateId（可选：{allowed}）", allowed=", ".join(ui_vector.UI_TEMPLATES)))
        theme_id = str(payload.get("themeId") or "").strip()
        project_id = payload.get("projectId")
        mode = str(payload.get("mode") or "append").strip().lower()
        if mode == "append":
            res = ui_vector.append_template_to_project(
                store,
                template_id,
                project_id=str(project_id) if project_id else None,
            )
            return {"ok": True, **res}
        if not theme_id:
            raise Problem(422, tr("缺少 UI 主题 themeId（可选：{allowed}）", allowed=", ".join(ui_vector.UI_THEMES)))
        res = ui_vector.apply_template_to_project(
            store,
            template_id,
            theme_id=theme_id,
            project_id=str(project_id) if project_id else None,
        )
        return {"ok": True, **res}

    @app.post("/ui/theme", dependencies=auth)
    def ui_apply_theme(payload: dict):
        from . import ui_vector
        theme_id = str(payload.get("themeId") or "").strip()
        if not theme_id:
            raise Problem(422, tr("缺少 UI 主题 themeId（可选：{allowed}）", allowed=", ".join(ui_vector.UI_THEMES)))
        project_id = payload.get("projectId")
        res = ui_vector.apply_operations(
            store,
            [{"op": "apply_theme", "themeId": theme_id}],
            project_id=str(project_id) if project_id else None,
        )
        return {"ok": True, **res}

    @app.post("/ui/mutate", dependencies=auth)
    def ui_mutate(payload: dict):
        from . import ui_vector
        ops = payload.get("operations")
        project_id = payload.get("projectId")
        res = ui_vector.apply_operations(
            store,
            ops if isinstance(ops, list) else [],
            project_id=str(project_id) if project_id else None,
        )
        return {"ok": True, **res}

    @app.post("/ui/undo", dependencies=auth)
    def ui_undo(payload: dict | None = None):
        from . import ui_vector
        pid = (payload or {}).get("projectId")
        return {"ok": True, **ui_vector.undo_project(store, project_id=str(pid) if pid else None)}

    @app.post("/ui/redo", dependencies=auth)
    def ui_redo(payload: dict | None = None):
        from . import ui_vector
        pid = (payload or {}).get("projectId")
        return {"ok": True, **ui_vector.redo_project(store, project_id=str(pid) if pid else None)}

    @app.post("/ui/export", dependencies=auth)
    def ui_export(payload: dict):
        from . import ui_vector
        fmt = str(payload.get("format") or "svg")
        ab_id = payload.get("artboardId")
        project_id = payload.get("projectId")
        exp = ui_vector.export_ui(
            store,
            fmt=fmt,
            artboard_id=str(ab_id) if ab_id else None,
            project_id=str(project_id) if project_id else None,
        )
        return {"ok": True, **exp}

    from . import cloud_client, cloud_gateway, skill_store

    app.include_router(cloud_client.create_local_router(), dependencies=auth)
    if cloud_mode:
        cloud_gateway.load_extension().mount(app, store)
    else:
        from .presets import store as preset_store
        from .vfx import gas
        preset_store.attach(store)
        gas.attach(store.root)
        app.include_router(skill_store.create_local_router(), dependencies=auth)
        from .workflow import api as workflow_api
        app.include_router(workflow_api.create_router(store), dependencies=auth)
        app.include_router(workflow_api.create_asset_router(store), dependencies=auth)
        app.include_router(workflow_api.create_webhook_router(store))

    return app


# Paths the cloud answers from the network. Everything else (workspace routes, /mcp) exists only on a user's
# own machine; a cloud behind a reverse proxy sees proxied requests as loopback, so they are refused outright.
_CLOUD_SURFACE = ("/health", "/cloud/", "/ops/", "/public/", "/console/", "/icon.png", "/icon.svg", "/favicon.ico")


def _cloud_guard(path: str) -> str | None:
    """The path the cloud serves for `path` (the console's `/__studio/api` prefix removed), or None to refuse."""
    if path.startswith("/__studio/api/"):
        path = path[len("/__studio/api"):]
    return path if path == "/health" or path.startswith(_CLOUD_SURFACE) else None
