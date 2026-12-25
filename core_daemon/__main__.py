import argparse
import logging
import multiprocessing
import os
import sys
from pathlib import Path

# Everything else of the app is imported where it is needed: a script of a workflow package would wait seconds for it, every time.


def _warn_if_non_loopback(host: str, port: int) -> None:
    from .remote_mcp import is_loopback_host

    if not is_loopback_host(host):
        logging.getLogger("core_daemon").warning(
            "AssetStudio main HTTP API is bound to non-loopback address %s:%d; the entire API is reachable on that address.",
            host,
            port,
        )


def main():
    multiprocessing.freeze_support()  # in the installed app a script that spreads its work starts this program again
    parser = argparse.ArgumentParser(description="AssetStudio local asset service")
    parser.add_argument("mode", choices=["serve", "mcp", "check-sqlite", "script"])
    parser.add_argument("--host", type=str, default=os.getenv("ASSET_STUDIO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("ASSET_STUDIO_CORE_PORT") or 4178))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--sqlite-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--job", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport when running in `mcp` mode (default: stdio)",
    )
    args = parser.parse_args()
    if args.mode == "check-sqlite":
        import sqlite3
        target = args.sqlite_file
        if target is None or not target.is_file():
            parser.exit(2, "Missing --sqlite-file\n")
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
        try:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
        finally:
            conn.close()
        if len(rows) != 1 or rows[0][0] != "ok":
            parser.exit(1, f"SQLite integrity check failed: {rows}\n")
        return
    if args.mode == "script":
        from .scripts.run_package_script import carry_out
        if args.job is None:
            parser.exit(2, "Missing --job\n")
        carry_out(args.job)
        sys.stdout.flush()
        os._exit(0)  # a thread that the script left behind must not keep the process alive
    from .store import Store, default_root, read_token
    if args.data_dir is None:
        try:
            args.data_dir = default_root()
        except RuntimeError as exc:
            parser.exit(2, f"{exc}\n")
    store = Store(args.data_dir)
    from .presets import store as preset_store
    from .vfx import gas
    preset_store.attach(store)
    gas.attach(store.root)
    if args.mode == "mcp":
        if args.transport == "stdio" and os.name == "nt":
            # scipy.special loads native runtimes that initialize stdio. On Windows
            # this blocks if the MCP reader already holds the stdin stream lock.
            import scipy.ndimage  # noqa: F401
            import scipy.signal  # noqa: F401
        from .mcp_compact import create_compact_mcp
        # Clients started this way are the user's own: they get the workshops' input-box entry (mcp_workflows).
        server = create_compact_mcp(store)
        if args.transport == "streamable-http":
            from contextlib import asynccontextmanager
            from fastapi import FastAPI
            from starlette.routing import Route
            import uvicorn
            from .api import build_mcp_streamable_asgi

            endpoint = build_mcp_streamable_asgi(server, read_token(store.root), bind_host=args.host)

            @asynccontextmanager
            async def _lifespan(_app: FastAPI):
                async with server.session_manager.run():
                    yield

            standalone = FastAPI(title="AssetStudio MCP", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)
            standalone.router.routes.append(Route("/mcp", endpoint=endpoint, methods=["GET", "POST", "DELETE", "OPTIONS"]))
            standalone.router.routes.append(Route("/mcp/", endpoint=endpoint, methods=["GET", "POST", "DELETE", "OPTIONS"]))
            _warn_if_non_loopback(args.host, args.port)
            uvicorn.run(standalone, host=args.host, port=args.port, access_log=False)
        else:
            server.run(transport="stdio")
    else:
        import uvicorn
        from .api import create_app
        from .cloud_client import load_shell_secrets
        from .cloud_gateway import require_cloud_dev_loopback
        require_cloud_dev_loopback(args.host)
        load_shell_secrets()
        _warn_if_non_loopback(args.host, args.port)
        # The agents that workflow steps start connect back to this port (ai.programs.resolve_mcp_connection).
        os.environ["ASSET_STUDIO_CORE_PORT"] = str(args.port)
        uvicorn.run(
            create_app(store, read_token(store.root), bind_host=args.host, bind_port=args.port),
            host=args.host,
            port=args.port,
            access_log=False,
        )


if __name__ == "__main__":
    main()
