"""SQLite persistence for workflow runs, interrupts, events, dispatches, spend, doubts and settings.

All tables live in `store.root / "workflows.db"` alongside LangGraph's SqliteSaver tables.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Mapping

from .types import TERMINAL_STATUSES

# Stands in front of `parent_interrupt_id` while the parent of a part is on its way back to that wait. The wait is asked anew
# there and takes the part over. In the database, so that a crash in between loses neither the way nor the parts.
RETURNING = "returning:"
# Before the identity of the step that started a part no wait has asked for yet (`gates.start_children`).
AHEAD = "ahead:"

_RUN_JSON_COLS: dict[str, str] = {
    "policy": "policy_json",
    "input": "input_json",
    "output": "output_json",
    # The package the run began with, which it keeps (`WorkflowDefinition.package`). NULL for a workflow of the app.
    "package": "package_json",
}
_RUN_SCALAR_COLS: frozenset[str] = frozenset({
    "run_id",
    "project_id",
    "workflow_id",
    "workflow_version",
    "domain",
    "graph",
    "title",
    "status",
    "current_node",
    "parent_run_id",
    "root_run_id",
    "parent_interrupt_id",
    "child_key",
    "component_id",
    "error",
    "locale",
    "final_asset_id",
    "created_at",
    "updated_at",
    "finished_at",
})
_RUN_CREATE_COLS: dict[str, tuple[str, bool]] = {
    **{col: (col, False) for col in _RUN_SCALAR_COLS},
    **{key: (db_col, True) for key, db_col in _RUN_JSON_COLS.items()},
}
_RUN_UPDATE_COLS: dict[str, tuple[str, bool]] = {
    key: spec for key, spec in _RUN_CREATE_COLS.items() if key != "run_id"
}

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS workflow_runs(
      run_id TEXT PRIMARY KEY,
      project_id TEXT,
      workflow_id TEXT NOT NULL,
      workflow_version INTEGER NOT NULL,
      domain TEXT NOT NULL,
      graph TEXT NOT NULL DEFAULT 'main',
      title TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT 'queued',
      current_node TEXT,
      parent_run_id TEXT,
      root_run_id TEXT NOT NULL,
      parent_interrupt_id TEXT,
      child_key TEXT,
      component_id TEXT,
      policy_json TEXT,
      input_json TEXT,
      output_json TEXT,
      package_json TEXT,
      error TEXT,
      locale TEXT,
      final_asset_id TEXT,
      created_at REAL NOT NULL,
      updated_at REAL NOT NULL,
      finished_at REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_workflow_runs_project_updated ON workflow_runs(project_id, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_workflow_runs_parent ON workflow_runs(parent_run_id)",
    "CREATE INDEX IF NOT EXISTS idx_workflow_runs_root ON workflow_runs(root_run_id)",
    # A recovery that asks for the same child again must never create a second one.
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_workflow_runs_child_lookup ON workflow_runs(parent_interrupt_id, child_key)",
    """
    CREATE TABLE IF NOT EXISTS workflow_interrupts(
      interrupt_id TEXT PRIMARY KEY,
      run_id TEXT NOT NULL,
      node_id TEXT NOT NULL,
      kind TEXT NOT NULL,
      payload_json TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'pending',
      decision_json TEXT,
      resolved_channel TEXT,
      action_token_hash TEXT,
      created_at REAL NOT NULL,
      resolved_at REAL,
      seen_at REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_workflow_interrupts_status ON workflow_interrupts(status)",
    "CREATE INDEX IF NOT EXISTS idx_workflow_interrupts_run ON workflow_interrupts(run_id)",
    """
    CREATE TABLE IF NOT EXISTS channel_dispatches(
      dispatch_id TEXT PRIMARY KEY,
      interrupt_id TEXT NOT NULL,
      channel TEXT NOT NULL,
      event TEXT NOT NULL,
      external_msg_id TEXT,
      status TEXT NOT NULL DEFAULT 'pending',
      error TEXT,
      sent_at REAL NOT NULL,
      UNIQUE(interrupt_id, channel, event)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_events(
      seq INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT NOT NULL,
      root_run_id TEXT NOT NULL,
      node_id TEXT,
      kind TEXT NOT NULL,
      payload_json TEXT NOT NULL,
      ts REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_workflow_events_root_seq ON workflow_events(root_run_id, seq)",
    """CREATE INDEX IF NOT EXISTS idx_workflow_timings ON workflow_events(root_run_id, seq)
       WHERE kind IN ('node_start','node_done')""",
    """CREATE INDEX IF NOT EXISTS idx_workflow_pictures ON workflow_events(root_run_id, seq)
       WHERE kind='log' AND json_type(CASE WHEN json_valid(payload_json) THEN payload_json END, '$.picture')='text'""",
    """
    CREATE TABLE IF NOT EXISTS workflow_once(
      run_id TEXT NOT NULL,
      key TEXT NOT NULL,
      value_json TEXT,
      state TEXT NOT NULL CHECK(state IN ('started', 'done')),
      at REAL NOT NULL,
      PRIMARY KEY(run_id, key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_spend(
      id TEXT PRIMARY KEY,
      root_run_id TEXT NOT NULL,
      run_id TEXT NOT NULL,
      node_id TEXT,
      kind TEXT NOT NULL,
      amount REAL NOT NULL,
      ts REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_workflow_spend_root ON workflow_spend(root_run_id)",
    """
    CREATE TABLE IF NOT EXISTS workflow_doubts(
      id TEXT PRIMARY KEY,
      root_run_id TEXT NOT NULL,
      run_id TEXT NOT NULL,
      body_json TEXT NOT NULL,
      ts REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_workflow_doubts_root ON workflow_doubts(root_run_id)",
    "CREATE INDEX IF NOT EXISTS idx_workflow_doubts_run ON workflow_doubts(run_id)",
    """
    CREATE TABLE IF NOT EXISTS workflow_procs(
      pid INTEGER NOT NULL,
      started REAL NOT NULL,
      run_id TEXT NOT NULL,
      node_id TEXT,
      name TEXT NOT NULL,
      PRIMARY KEY(pid, started)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_settings(
      key TEXT PRIMARY KEY,
      value_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_edits(
      run_id TEXT PRIMARY KEY,
      body_json TEXT NOT NULL,
      at REAL NOT NULL
    )
    """,
)

_REQUIRED_SCHEMA_OBJECTS: frozenset[str] = frozenset({
    "workflow_runs",
    "workflow_interrupts",
    "channel_dispatches",
    "workflow_events",
    "workflow_once",
    "workflow_spend",
    "workflow_doubts",
    "workflow_procs",
    "workflow_settings",
    "workflow_edits",
    "idx_workflow_runs_project_updated",
    "idx_workflow_runs_parent",
    "idx_workflow_runs_root",
    "idx_workflow_runs_child_lookup",
    "idx_workflow_interrupts_status",
    "idx_workflow_interrupts_run",
    "idx_workflow_events_root_seq",
    "idx_workflow_timings",
    "idx_workflow_pictures",
    "idx_workflow_spend_root",
    "idx_workflow_doubts_root",
    "idx_workflow_doubts_run",
})


# Before workflows had ids, a workshop had exactly one, and saved settings named the workshop. Those are the workflows
# now called "<workshop>.standard", all at version 1.


def _name_workflows(db: sqlite3.Connection) -> None:
    """Give the runs and approval defaults of an older database the workflow they belong to."""
    columns = {row["name"] for row in db.execute("PRAGMA table_info(workflow_runs)")}
    if "package_json" not in columns:
        db.execute("ALTER TABLE workflow_runs ADD COLUMN package_json TEXT")
    if "workflow_id" not in columns:
        db.execute("ALTER TABLE workflow_runs ADD COLUMN workflow_id TEXT NOT NULL DEFAULT ''")
        db.execute("ALTER TABLE workflow_runs ADD COLUMN workflow_version INTEGER NOT NULL DEFAULT 1")
    # Also rows an older version of the app added since: it does not fill the column.
    db.execute("UPDATE workflow_runs SET workflow_id = domain || '.standard' WHERE workflow_id = ''")
    row = db.execute("SELECT value_json FROM workflow_settings WHERE key='policy_defaults'").fetchone()
    saved = _decode_json(row["value_json"]) if row else None
    if isinstance(saved, dict) and "domains" in saved:
        domains = saved.pop("domains")
        saved["workflows"] = {f"{name}.standard": mode for name, mode in domains.items()} if isinstance(domains, dict) else {}
        db.execute("UPDATE workflow_settings SET value_json=? WHERE key='policy_defaults'", (_encode_json(saved),))


def _encode_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _decode_json(raw: str | None) -> Any:
    if raw is None:
        return None
    return json.loads(raw)


def _decode_run(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["policy"] = _decode_json(data.pop("policy_json"))
    data["input"] = _decode_json(data.pop("input_json"))
    data["output"] = _decode_json(data.pop("output_json"))
    data["package"] = _decode_json(data.pop("package_json"))
    return data


def _decode_interrupt(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["payload"] = _decode_json(data.pop("payload_json"))
    data["decision"] = _decode_json(data.pop("decision_json"))
    return data


def _decode_event(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["payload"] = _decode_json(data.pop("payload_json"))
    return data


def _prepare_run_columns(
    cols: Mapping[str, Any], allowed: Mapping[str, tuple[str, bool]]
) -> list[tuple[str, Any]]:
    prepared: list[tuple[str, Any]] = []
    for key, value in cols.items():
        spec = allowed.get(key)
        if spec is None:
            raise ValueError(f"Unknown workflow_runs column: {key!r}")
        db_col, is_json = spec
        encoded = None if (is_json and value is None) else (_encode_json(value) if is_json else value)
        prepared.append((db_col, encoded))
    return prepared


_SETTING_UP = threading.Lock()


class Records:
    """Workflow database access layer stored in `store.root / 'workflows.db'`."""

    def __init__(self, store: Any) -> None:
        self.root = Path(store.root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "workflows.db"
        self._ensure_schema()

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                if db.in_transaction:
                    db.rollback()
                raise

    def _is_set_up(self) -> bool:
        if not self.path.is_file():
            return False
        with closing(self.connect()) as db:
            if str(db.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
                return False
            existing = {row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")}
            columns = {row["name"] for row in db.execute("PRAGMA table_info(workflow_runs)")}
            return _REQUIRED_SCHEMA_OBJECTS.issubset(existing) and {"workflow_id", "package_json"} <= columns and not db.execute(
                "SELECT 1 FROM workflow_runs WHERE workflow_id = '' LIMIT 1").fetchone()

    def _ensure_schema(self) -> None:
        # The write lock is only taken for a file that is not set up yet.
        if self._is_set_up():
            return
        with _SETTING_UP:  # of two that switch a new file to WAL at once, SQLite refuses one without letting it wait
            if self._is_set_up():
                return
            with closing(self.connect()) as db:
                db.execute("PRAGMA journal_mode=WAL")
            with self.write() as db:
                for stmt in _SCHEMA_STATEMENTS:
                    db.execute(stmt)
                _name_workflows(db)

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def move_project(self, project_id: str, to: str) -> None:
        """All runs of a project belong to another one from now on."""
        with self.write() as db:
            db.execute("UPDATE workflow_runs SET project_id=? WHERE project_id=?", (to, project_id))

    def create_run(self, **cols: Any) -> dict[str, Any]:
        # Validate caller keys before adding defaults so invalid names always raise ValueError.
        for key in cols:
            if key not in _RUN_CREATE_COLS:
                raise ValueError(f"Unknown workflow_runs column: {key!r}")
        now = time.time()
        values: dict[str, Any] = dict(cols)
        run_id = values.get("run_id") or ("run_" + secrets.token_hex(8))
        values["run_id"] = run_id
        values.setdefault("domain", "")
        for key in ("workflow_id", "workflow_version"):
            if not values.get(key):
                raise ValueError(f"a workflow run needs {key}")
        values.setdefault("graph", "main")
        values.setdefault("title", "")
        values.setdefault("status", "queued")
        if "input" not in values:
            values["input"] = {}
        values.setdefault("created_at", now)
        values.setdefault("updated_at", values["created_at"])

        with self.write() as db:
            if not values.get("root_run_id"):
                parent_id = values.get("parent_run_id")
                if parent_id:
                    parent = db.execute(
                        "SELECT root_run_id FROM workflow_runs WHERE run_id=?", (parent_id,)
                    ).fetchone()
                    values["root_run_id"] = parent["root_run_id"] if parent else parent_id
                else:
                    values["root_run_id"] = run_id
            prepared = _prepare_run_columns(values, _RUN_CREATE_COLS)
            col_sql = ", ".join(db_col for db_col, _ in prepared)
            placeholders = ", ".join("?" for _ in prepared)
            params = [val for _, val in prepared]
            db.execute(f"INSERT INTO workflow_runs({col_sql}) VALUES({placeholders})", params)
            row = db.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
        return _decode_run(row)

    def run(self, run_id: str) -> dict[str, Any] | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
        return _decode_run(row) if row else None

    def runs(
        self,
        project: str | None = None,
        domain: str | None = None,
        workflow: str | None = None,
        limit: int = 50,
        parents_only: bool = True,
        open_first: bool = False,
        final_asset: str | None = None,
    ) -> list[dict[str, Any]]:
        """The newest runs. `open_first`: before them those that are not over, so that none is out of sight because of its age."""
        clauses: list[str] = []
        params: list[Any] = []
        if project is not None:
            clauses.append("project_id = ?")
            params.append(project)
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        if workflow is not None:
            clauses.append("workflow_id = ?")
            params.append(workflow)
        if final_asset is not None:
            clauses.append("final_asset_id = ?")
            params.append(final_asset)
        if parents_only:
            clauses.append("parent_run_id IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "updated_at DESC, created_at DESC"
        if open_first:
            order = f"status IN ({', '.join('?' * len(TERMINAL_STATUSES))}), {order}"
            params.extend(TERMINAL_STATUSES)
        params.append(int(limit))
        with closing(self.connect()) as db:
            rows = db.execute(
                f"SELECT * FROM workflow_runs {where} ORDER BY {order} LIMIT ?",
                params,
            ).fetchall()
        return [_decode_run(row) for row in rows]

    def finished_vfx(self, project: str | None) -> list[dict[str, Any]]:
        """Read only lightweight release digests. Never hydrate all source graphs for a gallery."""
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT run_id, root_run_id, component_id, title, project_id, updated_at,
                          json_extract(output_json, '$.digest') AS digest FROM workflow_runs
                     WHERE domain = 'vfx' AND status = 'completed'
                       AND (? IS NULL OR project_id = ?)
                       AND json_extract(output_json, '$.digest.passed') = 1
                       AND json_extract(output_json, '$.digest.file') IS NOT NULL
                     ORDER BY updated_at DESC, run_id DESC""",
                (project, project),
            ).fetchall()
        return [{**dict(row), "digest": _decode_json(row["digest"])} for row in rows]

    def children(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT * FROM workflow_runs WHERE parent_run_id=? ORDER BY created_at ASC, run_id ASC",
                (run_id,),
            ).fetchall()
        return [_decode_run(row) for row in rows]

    def latest_children(self, run_id: str) -> list[dict[str, Any]]:
        """Select before reading the input and output blobs. Keep first appearance order.
        A child still on the timeline wins over a later one dropped by a rollback.
        """
        with closing(self.connect()) as db:
            rows = db.execute("""
                WITH parts AS (
                    SELECT run_id, graph, child_key, parent_interrupt_id,
                           row_number() OVER (ORDER BY created_at, run_id) AS seq
                    FROM workflow_runs WHERE parent_run_id=?
                ), ranked AS (
                    SELECT run_id, min(seq) OVER (PARTITION BY graph, child_key) AS appearance,
                           row_number() OVER (PARTITION BY graph, child_key
                               ORDER BY (coalesce(parent_interrupt_id, '') <> '') DESC, seq DESC) AS priority
                    FROM parts
                )
                SELECT r.* FROM ranked JOIN workflow_runs r USING (run_id)
                WHERE ranked.priority=1 ORDER BY ranked.appearance
            """, (run_id,)).fetchall()
        return [_decode_run(row) for row in rows]

    def child(self, parent_interrupt_id: str, key: str) -> dict[str, Any] | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT * FROM workflow_runs WHERE parent_interrupt_id=? AND child_key=?",
                (parent_interrupt_id, key),
            ).fetchone()
        return _decode_run(row) if row else None

    def take_over(self, parent_run_id: str, graph: str, key: str, interrupt_id: str) -> dict[str, Any] | None:
        """The part a returning parent brings along for this key, or one it started ahead, from now on a part of the wait
        `interrupt_id`."""
        with self.write() as db:
            db.execute(
                "UPDATE workflow_runs SET parent_interrupt_id=? WHERE parent_run_id=? AND graph=? AND child_key=? "
                "AND (substr(parent_interrupt_id, 1, ?)=? OR substr(parent_interrupt_id, 1, ?)=?)",
                (interrupt_id, parent_run_id, graph, key, len(RETURNING), RETURNING, len(AHEAD), AHEAD))
        return self.child(interrupt_id, key)

    def go_back(self, moves: Iterable[tuple[dict[str, Any], str, float | None, str | None]],
                *, replaced: Mapping[str, set[str]]) -> bool:
        """Give several runs the status they go back with, all of them or none, and in the same step forget what their old way
        left behind. A move: the run as it was read, its new status, the time of the point it goes back to (None: it stays
        where it is), and the wait there whose parts it keeps."""
        now = time.time()
        with self.write() as db:
            for run, status, since, wait in moves:
                run_id = run["run_id"]
                changed = db.execute(
                    "UPDATE workflow_runs SET status=?, error=NULL, output_json=NULL, final_asset_id=NULL, "
                    "finished_at=CASE WHEN ? THEN finished_at END, "
                    "current_node=CASE WHEN ? THEN current_node END, updated_at=? WHERE run_id=? AND status=?",
                    (status, status == "cancelled", since is None, now, run_id, run["status"]))
                if changed.rowcount != 1:
                    db.rollback()
                    return False
                self._forget_outcome(db, run_id)
                if since is not None:
                    self._forget(db, run_id, since)
                if wait:
                    db.execute("UPDATE workflow_runs SET parent_interrupt_id=? WHERE parent_interrupt_id=?", (RETURNING + wait, wait))
                    # Leave invalidated consumers on the old timeline. The runtime drops them with the other
                    # obsolete parts, even if it has to finish the rollback after a restart.
                    db.executemany("UPDATE workflow_runs SET parent_interrupt_id=? WHERE parent_interrupt_id=? AND child_key=?",
                                   ((wait, RETURNING + wait, key) for key in replaced.get(wait, ())))
        return True

    def stay(self, moves: Iterable[tuple[dict[str, Any], str, float | None, str | None]]) -> None:
        """Take `go_back` back. What the runs had kept is gone; they make it anew if they need it."""
        with self.write() as db:
            for run, _, _, wait in moves:
                old = _prepare_run_columns({key: run[key] for key in (
                    "status", "error", "output", "final_asset_id", "finished_at", "current_node")}, _RUN_UPDATE_COLS)
                db.execute(f"UPDATE workflow_runs SET {', '.join(f'{col}=?' for col, _ in old)} WHERE run_id=?",
                           [*(value for _, value in old), run["run_id"]])
                if wait:
                    db.execute("UPDATE workflow_runs SET parent_interrupt_id=? WHERE parent_interrupt_id=?", (wait, RETURNING + wait))

    def forget(self, run_id: str, since: float = 0.0) -> None:
        """Forget what a run kept, marked and noted from this moment on."""
        with self.write() as db:
            self._forget(db, run_id, since)

    @staticmethod
    def _forget(db: sqlite3.Connection, run_id: str, since: float) -> None:
        db.execute("DELETE FROM workflow_once WHERE run_id=? AND at>=?", (run_id, since))
        db.execute("DELETE FROM workflow_doubts WHERE run_id=? AND ts>=?", (run_id, since))

    def delete_tree(self, root_run_id: str) -> list[str]:
        """Remove a root run, its child runs and everything recorded about them. Returns the removed run ids."""
        with self.write() as db:
            ids = [row["run_id"] for row in
                   db.execute("SELECT run_id FROM workflow_runs WHERE root_run_id=?", (root_run_id,)).fetchall()]
            marks = ", ".join("?" for _ in ids)
            # A finished run's notices are filed under its run id, an approval's under the interrupt id.
            db.execute(
                f"DELETE FROM channel_dispatches WHERE interrupt_id IN ({marks}) OR interrupt_id IN "
                f"(SELECT interrupt_id FROM workflow_interrupts WHERE run_id IN ({marks}))", [*ids, *ids])
            for table in ("workflow_interrupts", "workflow_once", "workflow_edits"):
                db.execute(f"DELETE FROM {table} WHERE run_id IN ({marks})", ids)
            for table in ("workflow_events", "workflow_spend", "workflow_doubts", "workflow_runs"):
                db.execute(f"DELETE FROM {table} WHERE root_run_id=?", (root_run_id,))
        return ids

    def set_status(
        self,
        run_id: str,
        status: str,
        *,
        expect: Iterable[str] | None = None,
        **cols: Any,
    ) -> bool:
        return bool(self._transition(run_id, status, expect, cols, publish=False))

    def transition_event(self, run_id: str, status: str, *, expect: Iterable[str] | None, **cols: Any) -> dict[str, Any] | None:
        """Commit the new status and its stream cursor in one transaction."""
        saved = self._transition(run_id, status, expect, cols, publish=True)
        return saved if isinstance(saved, dict) else None

    def _transition(self, run_id: str, status: str, expect: Iterable[str] | None,
                    cols: dict[str, Any], *, publish: bool) -> bool | dict[str, Any]:
        prepared = _prepare_run_columns(cols, _RUN_UPDATE_COLS)
        expected: tuple[str, ...] | None = None
        if expect is not None:
            expected = (expect,) if isinstance(expect, str) else tuple(expect)
            if not expected:
                return False

        now = time.time()
        assignments: list[tuple[str, Any]] = [("status", status), *prepared]
        if status in ("running", "completed") and "error" not in cols:
            assignments.append(("error", None))
        if "updated_at" not in cols:
            assignments.append(("updated_at", now))
        if "finished_at" not in cols:
            assignments.append(("finished_at", now if status in TERMINAL_STATUSES else None))

        set_sql = ", ".join(f"{db_col}=?" for db_col, _ in assignments)
        params: list[Any] = [val for _, val in assignments]
        params.append(run_id)
        where_sql = "run_id=?"
        if expected is not None:
            placeholders = ", ".join("?" for _ in expected)
            where_sql += f" AND status IN ({placeholders})"
            params.extend(expected)

        with self.write() as db:
            cur = db.execute(f"UPDATE workflow_runs SET {set_sql} WHERE {where_sql}", params)
            if not publish or cur.rowcount != 1:
                return cur.rowcount == 1
            root = db.execute("SELECT root_run_id FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()[0]
            payload = {"status": status}
            if cols.get("error"):
                payload["error"] = cols["error"]
            return self._insert_event(db, run_id, root, None, "run_status", payload)

    def update_run(self, run_id: str, **cols: Any) -> dict[str, Any] | None:
        prepared = _prepare_run_columns(cols, _RUN_UPDATE_COLS)
        if not prepared:
            return self.run(run_id)
        if "updated_at" not in cols:
            prepared.append(("updated_at", time.time()))
        set_sql = ", ".join(f"{db_col}=?" for db_col, _ in prepared)
        params = [val for _, val in prepared]
        params.append(run_id)
        with self.write() as db:
            db.execute(f"UPDATE workflow_runs SET {set_sql} WHERE run_id=?", params)
            row = db.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
        return _decode_run(row) if row else None

    # ------------------------------------------------------------------
    # Interrupts
    # ------------------------------------------------------------------

    def add_interrupt(self, request: Mapping[str, Any], token_hash: str | None = None) -> bool:
        interrupt_id = str(request["interruptId"])
        run_id = str(request["runId"])
        node_id = str(request.get("nodeId") or "")
        kind = str(request.get("kind") or "")
        raw_created = request.get("createdAt")
        created_at = float(raw_created) if raw_created is not None else time.time()
        payload_json = _encode_json(dict(request))
        with self.write() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO workflow_interrupts("
                "interrupt_id, run_id, node_id, kind, payload_json, status, action_token_hash, created_at"
                ") VALUES(?, ?, ?, ?, ?, 'pending', ?, ?)",
                (interrupt_id, run_id, node_id, kind, payload_json, token_hash, created_at),
            )
            return cur.rowcount == 1

    def interrupt(self, interrupt_id: str) -> dict[str, Any] | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT * FROM workflow_interrupts WHERE interrupt_id=?", (interrupt_id,)
            ).fetchone()
        return _decode_interrupt(row) if row else None

    def decisions_for(self, run_id: str, node_id: str) -> list[dict[str, Any]]:
        """Resolved actions of this node, excluding child runs and unanswered questions."""
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT decision_json FROM workflow_interrupts WHERE run_id=? AND node_id=? AND status='resolved' "
                "ORDER BY resolved_at, interrupt_id", (run_id, node_id),
            )
            return [_decode_json(row[0]) for row in rows]

    def pending_interrupts(self, root_run_id: str | None = None) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            if root_run_id is None:
                rows = db.execute(
                    "SELECT * FROM workflow_interrupts WHERE status='pending' "
                    "ORDER BY created_at ASC, interrupt_id ASC"
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT i.* FROM workflow_interrupts i "
                    "LEFT JOIN workflow_runs r ON r.run_id = i.run_id "
                    "WHERE i.status = 'pending' AND COALESCE(r.root_run_id, i.run_id) = ? "
                    "ORDER BY i.created_at ASC, i.interrupt_id ASC",
                    (root_run_id,),
                ).fetchall()
        return [_decode_interrupt(row) for row in rows]

    def resolve_interrupt(self, interrupt_id: str, decision: Any, channel: str) -> bool:
        decision_json = _encode_json(decision)
        now = time.time()
        with self.write() as db:
            cur = db.execute(
                "UPDATE workflow_interrupts "
                "SET status='resolved', decision_json=?, resolved_channel=?, resolved_at=? "
                "WHERE interrupt_id=? AND status='pending'",
                (decision_json, channel, now, interrupt_id),
            )
            return cur.rowcount == 1

    def note_problem(self, interrupt_id: str, text: str) -> bool:
        """Say at a question that is still open why the last answer did not settle it."""
        with self.write() as db:
            return db.execute(
                "UPDATE workflow_interrupts SET payload_json=json_set(payload_json, '$.problem', ?) "
                "WHERE interrupt_id=? AND status='pending'", (text, interrupt_id)).rowcount == 1

    def cancel_interrupts(self, run_id: str, keep: Iterable[str] = ()) -> int:
        """Close the open questions of a run. `keep`: except the ones its graph still asks."""
        now, kept = time.time(), list(keep)
        with self.write() as db:
            cur = db.execute(
                "UPDATE workflow_interrupts SET status='cancelled', resolved_at=? "
                f"WHERE run_id=? AND status='pending' AND interrupt_id NOT IN ({', '.join('?' for _ in kept)})",
                (now, run_id, *kept),
            )
            return cur.rowcount

    def mark_seen(self, interrupt_id: str) -> bool:
        now = time.time()
        with self.write() as db:
            cur = db.execute(
                "UPDATE workflow_interrupts SET seen_at=COALESCE(seen_at, ?) WHERE interrupt_id=?",
                (now, interrupt_id),
            )
            return cur.rowcount == 1

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def add_event(
        self,
        run_id: str,
        root_run_id: str,
        node_id: str | None,
        kind: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.write() as db:
            return self._insert_event(db, run_id, root_run_id, node_id, kind, payload)

    @staticmethod
    def _insert_event(db: sqlite3.Connection, run_id: str, root_run_id: str, node_id: str | None,
                      kind: str, payload: Mapping[str, Any] | None) -> dict[str, Any]:
        payload_json = _encode_json({} if payload is None else dict(payload))
        ts = time.time()
        cur = db.execute(
            "INSERT INTO workflow_events(run_id, root_run_id, node_id, kind, payload_json, ts) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (run_id, root_run_id, node_id, kind, payload_json, ts),
        )
        seq = cur.lastrowid
        return {
            "seq": seq,
            "run_id": run_id,
            "root_run_id": root_run_id,
            "node_id": node_id,
            "kind": kind,
            "payload": _decode_json(payload_json),
            "ts": ts,
        }

    def events(self, root_run_id: str, after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT seq, run_id, root_run_id, node_id, kind, payload_json, ts "
                "FROM workflow_events "
                "WHERE root_run_id=? AND seq>? "
                "ORDER BY seq ASC LIMIT ?",
                (root_run_id, int(after), int(limit)),
            ).fetchall()
        return [_decode_event(row) for row in rows]

    def progress_pictures(self, root: str, cursor: int) -> list[dict[str, Any]]:
        """Only the picture references up to the detail cursor. No replay of prompts, tools or other logs."""
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT seq, run_id, json_extract(payload_json, '$.picture'), json_extract(payload_json, '$.text') "
                "FROM workflow_events INDEXED BY idx_workflow_pictures "
                "WHERE root_run_id=? AND seq<=? AND kind='log' "
                "AND json_type(CASE WHEN json_valid(payload_json) THEN payload_json END, '$.picture')='text' ORDER BY seq",
                (root, cursor),
            )
            return [{"seq": seq, "runId": owner, "src": src, "label": label} for seq, owner, src, label in rows]

    def activity_events(self, root: str) -> tuple[list[sqlite3.Row], list[sqlite3.Row]]:
        """An on-demand snapshot of the tree's clocks. Never read tool arguments, output, prompts or file paths."""
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            runs = db.execute("SELECT run_id, parent_run_id, workflow_id, graph, created_at, finished_at "
                              "FROM workflow_runs WHERE root_run_id=?", (root,)).fetchall()
            events = db.execute(
                "SELECT run_id, node_id, kind, ts, json_extract(payload_json, '$.status') AS status, "
                "json_extract(payload_json, '$.activity') AS activity, json_extract(payload_json, '$.start') AS start, "
                "json_extract(payload_json, '$.seconds') AS seconds, json_extract(payload_json, '$.ok') AS ok, "
                "json_extract(payload_json, '$.name') AS name FROM workflow_events "
                "WHERE root_run_id=? AND kind IN ('run_status','activity','tool','rollback','node_done') ORDER BY seq", (root,)
            ).fetchall()
        return runs, events

    def timing_events(self, root: str) -> tuple[int, list[dict[str, Any]]]:
        """Read only timing events up to the cursor. Other events stay in the paged feed."""
        with closing(self.connect()) as db:
            cursor = db.execute(
                "SELECT COALESCE(MAX(seq),0) FROM workflow_events WHERE root_run_id=?", (root,)
            ).fetchone()[0]
            rows = db.execute(
                "SELECT e.*, r.workflow_id, r.graph FROM workflow_events AS e INDEXED BY idx_workflow_timings "
                "LEFT JOIN workflow_runs AS r ON r.run_id=e.run_id "
                "WHERE e.root_run_id=? AND e.seq<=? AND e.kind IN ('node_start','node_done') ORDER BY e.seq",
                (root, cursor),
            ).fetchall()
            # Never load a rollback's comment or files into the progress feed.
            returns = db.execute(
                "SELECT run_id, seq, ts FROM workflow_events WHERE root_run_id=? AND seq<=? AND kind='rollback'",
                (root, cursor),
            ).fetchall()
        events = [_decode_event(row) for row in rows]
        if returns:
            events.extend({**dict(row), "kind": "rollback", "node_id": None, "payload": {},
                           "workflow_id": None, "graph": None} for row in returns)
            events.sort(key=lambda event: event["seq"])
        return cursor, events

    def ran_model(self, root: str, program: str, model: str) -> bool:
        """The same command-line provider has already accepted this model within this run tree."""
        with closing(self.connect()) as db:
            return db.execute(
                "SELECT 1 FROM workflow_events WHERE root_run_id=? AND kind='activity' "
                "AND json_extract(payload_json, '$.activity')='agent' AND json_extract(payload_json, '$.ok')=1 "
                "AND json_extract(payload_json, '$.program')=? AND json_extract(payload_json, '$.model')=? LIMIT 1",
                (root, program, model)).fetchone() is not None

    def starts_in_vain(self, root_run_id: str) -> int:
        """How often the app has found the same run of this tree cut off when it started, since a step was last finished."""
        with closing(self.connect()) as db:
            return db.execute(
                "SELECT COALESCE(MAX(times), 0) FROM (SELECT COUNT(*) AS times FROM workflow_events "
                "WHERE root_run_id=:root AND kind='run_status' AND json_extract(payload_json, '$.status')='interrupted' AND seq > "
                "COALESCE((SELECT MAX(seq) FROM workflow_events WHERE root_run_id=:root AND kind='node_done'), 0) GROUP BY run_id)",
                {"root": root_run_id}).fetchone()[0]

    # ------------------------------------------------------------------
    # Channel dispatches
    # ------------------------------------------------------------------

    def add_dispatch(self, interrupt_id: str, channel: str, event: str) -> str | None:
        dispatch_id = "dsp_" + secrets.token_hex(8)
        key_interrupt = "" if interrupt_id is None else str(interrupt_id)
        now = time.time()
        with self.write() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO channel_dispatches("
                "dispatch_id, interrupt_id, channel, event, status, sent_at"
                ") VALUES(?, ?, ?, ?, 'pending', ?)",
                (dispatch_id, key_interrupt, channel, event, now),
            )
            return dispatch_id if cur.rowcount == 1 else None

    def clear_outcome_dispatches(self, run_id: str) -> None:
        """Forget that this run's end was announced: it runs again, and its next end is news."""
        with self.write() as db:
            self._forget_outcome(db, run_id)

    @staticmethod
    def _forget_outcome(db: sqlite3.Connection, run_id: str) -> None:
        db.execute("DELETE FROM channel_dispatches WHERE interrupt_id=? AND event IN ('done', 'failed')", (run_id,))

    def finish_dispatch(
        self,
        dispatch_id: str,
        status: str,
        external_id: str | None = None,
        error: str | None = None,
    ) -> bool:
        now = time.time()
        with self.write() as db:
            cur = db.execute(
                "UPDATE channel_dispatches "
                "SET status=?, external_msg_id=COALESCE(?, external_msg_id), error=?, sent_at=? "
                "WHERE dispatch_id=?",
                (status, external_id, error, now, dispatch_id),
            )
            return cur.rowcount == 1

    # ------------------------------------------------------------------
    # Idempotency memo (workflow_once)
    # ------------------------------------------------------------------

    def once_begin(self, run_id: str, key: str, *, lasting: bool = False) -> Literal["new", "started", "done"]:
        now = -1.0 if lasting else time.time()  # older than any moment `forget` can be given
        with self.write() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO workflow_once(run_id, key, value_json, state, at) "
                "VALUES(?, ?, NULL, 'started', ?)",
                (run_id, key, now),
            )
            if cur.rowcount == 1:
                return "new"
            row = db.execute(
                "SELECT state FROM workflow_once WHERE run_id=? AND key=?",
                (run_id, key),
            ).fetchone()
            return "done" if row and row["state"] == "done" else "started"

    def once_done(self, run_id: str, key: str, value: Any, *,
                  spend: tuple[str, str, str, float] | None = None) -> None:
        """Commit a result and its optional usage in the same transaction, once per operation."""
        now = time.time()
        value_json = _encode_json(value)
        with self.write() as db:
            if spend is not None:
                root, node, kind, amount = spend
                changed = db.execute(
                    "UPDATE workflow_once SET state='done', value_json=?, at=? "
                    "WHERE run_id=? AND key=? AND state='started'", (value_json, now, run_id, key)
                )
                if changed.rowcount != 1:
                    raise ValueError("Result requires an open operation")
                db.execute(
                    "INSERT INTO workflow_spend(id, root_run_id, run_id, node_id, kind, amount, ts) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?)",
                    ("sp_" + secrets.token_hex(8), root, run_id, node, kind, amount, now),
                )
                return
            db.execute(
                "INSERT INTO workflow_once(run_id, key, value_json, state, at) "
                "VALUES(?, ?, ?, 'done', ?) "
                "ON CONFLICT(run_id, key) DO UPDATE SET value_json=excluded.value_json, state='done', at=excluded.at",
                (run_id, key, value_json, now),
            )

    def once_clear(self, run_id: str, key: str) -> None:
        """Forget an action that is known not to have happened, so that it may be tried again."""
        with self.write() as db:
            db.execute("DELETE FROM workflow_once WHERE run_id=? AND key=? AND state='started'", (run_id, key))

    def once_get(self, run_id: str, key: str) -> dict[str, Any] | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT state, value_json FROM workflow_once WHERE run_id=? AND key=?",
                (run_id, key),
            ).fetchone()
        if not row:
            return None
        return {"state": row["state"], "value": _decode_json(row["value_json"])}

    # ------------------------------------------------------------------
    # Spend tracking
    # ------------------------------------------------------------------

    def add_spend(
        self,
        root_run_id: str,
        run_id: str,
        node_id: str | None,
        kind: str,
        amount: float,
    ) -> str:
        spend_id = "sp_" + secrets.token_hex(8)
        ts = time.time()
        with self.write() as db:
            db.execute(
                "INSERT INTO workflow_spend(id, root_run_id, run_id, node_id, kind, amount, ts) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (spend_id, root_run_id, run_id, node_id, kind, float(amount), ts),
            )
        return spend_id

    def spent(self, root_run_id: str) -> dict[str, float]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT kind, SUM(amount) AS total FROM workflow_spend WHERE root_run_id=? GROUP BY kind",
                (root_run_id,),
            ).fetchall()
        return {row["kind"]: float(row["total"]) for row in rows if row["total"] is not None}

    # ------------------------------------------------------------------
    # Doubts
    # ------------------------------------------------------------------

    def add_doubt(self, root_run_id: str, run_id: str, body: Mapping[str, Any]) -> str:
        doubt_id = "dbt_" + secrets.token_hex(8)
        ts = time.time()
        body_json = _encode_json(dict(body))
        with self.write() as db:
            db.execute(
                "INSERT INTO workflow_doubts(id, root_run_id, run_id, body_json, ts) "
                "VALUES(?, ?, ?, ?, ?)",
                (doubt_id, root_run_id, run_id, body_json, ts),
            )
        return doubt_id

    def doubts(self, root_run_id: str) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT body_json FROM workflow_doubts WHERE root_run_id=? ORDER BY ts ASC, rowid ASC",
                (root_run_id,),
            ).fetchall()
        return [_decode_json(row["body_json"]) for row in rows]

    # ------------------------------------------------------------------
    # Child processes
    # ------------------------------------------------------------------

    def add_proc(self, pid: int, started: float, run_id: str, node_id: str | None, name: str) -> None:
        with self.write() as db:
            db.execute(
                "INSERT OR REPLACE INTO workflow_procs(pid, started, run_id, node_id, name) "
                "VALUES(?, ?, ?, ?, ?)",
                (int(pid), float(started), run_id, node_id, name),
            )

    def remove_proc(self, pid: int, started: float) -> bool:
        with self.write() as db:
            cur = db.execute(
                "DELETE FROM workflow_procs WHERE pid=? AND started=?",
                (int(pid), float(started)),
            )
            return cur.rowcount > 0

    def procs(self) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT pid, started, run_id, node_id, name FROM workflow_procs ORDER BY started ASC, pid ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Settings & edits
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with closing(self.connect()) as db:
            row = db.execute("SELECT value_json FROM workflow_settings WHERE key=?", (key,)).fetchone()
        return _decode_json(row["value_json"]) if row else default

    def default_setting(self, key: str, value: Any) -> None:
        """Initialize once, preserving any preference saved while a connection was opening."""
        with self.write() as db:
            db.execute(
                "INSERT OR IGNORE INTO workflow_settings(key, value_json) VALUES(?, ?)",
                (key, _encode_json(value)),
            )

    def put_setting(self, key: str, value: Any) -> None:
        value_json = _encode_json(value)
        with self.write() as db:
            db.execute(
                "INSERT OR REPLACE INTO workflow_settings(key, value_json) VALUES(?, ?)",
                (key, value_json),
            )

    def settings_with_prefix(self, prefix: str) -> list[tuple[str, Any]]:
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT key, value_json FROM workflow_settings WHERE key LIKE ? ESCAPE '\\' ORDER BY key ASC",
                (escaped,),
            ).fetchall()
        return [(str(row["key"]), _decode_json(row["value_json"])) for row in rows]

    def delete_setting(self, key: str) -> bool:
        with self.write() as db:
            cur = db.execute("DELETE FROM workflow_settings WHERE key=?", (key,))
            return cur.rowcount > 0

    def edits(self, run_id: str) -> Any:
        with closing(self.connect()) as db:
            row = db.execute("SELECT body_json FROM workflow_edits WHERE run_id=?", (run_id,)).fetchone()
        return _decode_json(row["body_json"]) if row else []

    def put_edits(self, run_id: str, body: Any) -> None:
        body_json = _encode_json(body)
        now = time.time()
        with self.write() as db:
            db.execute(
                "INSERT OR REPLACE INTO workflow_edits(run_id, body_json, at) VALUES(?, ?, ?)",
                (run_id, body_json, now),
            )
