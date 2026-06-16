"""
storage.py — persistence behind a small interface so the backend can later be swapped from
SQLite to SQL Server WITHOUT touching council.py / app.py / eval.py.

Pipeline code only ever touches the abstract `Storage` interface. The SQLite implementation
keeps its schema SQL-Server-portable:
  * surrogate keys are plain INTEGER PRIMARY KEY  (SQL Server: INT IDENTITY(1,1) PRIMARY KEY)
  * timestamps are ISO-8601 TEXT                  (SQL Server: DATETIME2 / NVARCHAR)
  * booleans are INTEGER 0/1                       (SQL Server: BIT)
  * structured sub-objects are stored as JSON TEXT (SQL Server: NVARCHAR(MAX))
  * all queries are parameterized with '?'         (pyodbc also uses '?'-style params)
No SQLite-only features (AUTOINCREMENT keyword, JSON1 functions, UPSERT) are relied upon.

To add SQL Server: subclass `Storage`, implement the same methods against pyodbc, and change
one line where the app constructs its storage object. A skeleton is at the bottom of this file.
"""

from __future__ import annotations

import os
import json
import sqlite3
import datetime
from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import List, Dict, Any, Optional

# Type-only import; avoids a hard runtime dependency cycle.
try:
    from council import CouncilResult
except Exception:  # pragma: no cover
    CouncilResult = Any  # type: ignore


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


# =============================================================================================
# Interface
# =============================================================================================
class Storage(ABC):
    """Backend-agnostic persistence interface. Implementations: SQLiteStorage (here),
    SQLServerStorage (skeleton below)."""

    @abstractmethod
    def init_schema(self) -> None: ...

    # ---- council runs ----
    @abstractmethod
    def save_run(self, result: "CouncilResult") -> int: ...

    @abstractmethod
    def list_runs(self, limit: int = 50) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]: ...

    # ---- eval ----
    @abstractmethod
    def create_eval_run(self, dataset: str, n_questions: int, notes: str = "") -> int: ...

    @abstractmethod
    def save_eval_result(self, eval_run_id: int, row: Dict[str, Any]) -> int: ...

    @abstractmethod
    def get_eval_results(self, eval_run_id: int) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def list_eval_runs(self, limit: int = 50) -> List[Dict[str, Any]]: ...


# =============================================================================================
# SQLite implementation
# =============================================================================================
class SQLiteStorage(Storage):
    # DDL kept SQL-Server-portable (see module docstring). One file = one DB.
    SCHEMA = [
        """
        CREATE TABLE IF NOT EXISTS runs (
            id                          INTEGER PRIMARY KEY,
            created_at                  TEXT    NOT NULL,
            question                    TEXT    NOT NULL,
            preset                      TEXT,
            chairman                    TEXT,
            search_enabled              INTEGER NOT NULL DEFAULT 0,
            search_results_json         TEXT,
            council_keys_json           TEXT,
            combined_ranking_json       TEXT,
            anon_map_json               TEXT,
            final_answer                TEXT,
            chairman_ok                 INTEGER NOT NULL DEFAULT 0,
            chairman_latency            REAL,
            chairman_prompt_tokens      INTEGER,
            chairman_completion_tokens  INTEGER,
            chairman_error              TEXT,
            started_at                  TEXT,
            finished_at                 TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS stage1_answers (
            id                  INTEGER PRIMARY KEY,
            run_id              INTEGER NOT NULL,
            model_key           TEXT,
            label               TEXT,
            family              TEXT,
            answer              TEXT,
            ok                  INTEGER NOT NULL DEFAULT 0,
            latency             REAL,
            prompt_tokens       INTEGER,
            completion_tokens   INTEGER,
            error               TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS stage2_reviews (
            id                  INTEGER PRIMARY KEY,
            run_id              INTEGER NOT NULL,
            model_key           TEXT,
            label               TEXT,
            raw                 TEXT,
            ranking_json        TEXT,
            parse_ok            INTEGER NOT NULL DEFAULT 0,
            latency             REAL,
            prompt_tokens       INTEGER,
            completion_tokens   INTEGER,
            error               TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS eval_runs (
            id              INTEGER PRIMARY KEY,
            created_at      TEXT NOT NULL,
            dataset         TEXT,
            n_questions     INTEGER,
            notes           TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS eval_results (
            id              INTEGER PRIMARY KEY,
            eval_run_id     INTEGER NOT NULL,
            question_id     INTEGER,
            question        TEXT,
            condition       TEXT,
            subject         TEXT,
            predicted       TEXT,
            gold            TEXT,
            correct         INTEGER NOT NULL DEFAULT 0,
            latency         REAL,
            parse_fail_rate REAL,
            raw_json        TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS ix_stage1_run   ON stage1_answers(run_id)",
        "CREATE INDEX IF NOT EXISTS ix_stage2_run   ON stage2_reviews(run_id)",
        "CREATE INDEX IF NOT EXISTS ix_evalres_run  ON eval_results(eval_run_id)",
    ]

    def __init__(self, path: str = "council.db"):
        self.path = path
        self.init_schema()

    # connections are short-lived; check_same_thread=False lets Streamlit's reruns share the file
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def init_schema(self) -> None:
        with self._conn() as conn:
            for ddl in self.SCHEMA:
                conn.execute(ddl)

    # ---- council runs ----
    def save_run(self, result: "CouncilResult") -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (
                    created_at, question, preset, chairman, search_enabled, search_results_json,
                    council_keys_json, combined_ranking_json, anon_map_json, final_answer,
                    chairman_ok, chairman_latency, chairman_prompt_tokens,
                    chairman_completion_tokens, chairman_error, started_at, finished_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    _now_iso(), result.question, result.preset, result.chairman_key,
                    1 if result.search_enabled else 0, json.dumps(result.search_results),
                    json.dumps(result.council_keys),
                    json.dumps([[mk, sc] for mk, sc in result.combined_ranking]),
                    json.dumps(result.anon_map), result.final_answer,
                    1 if result.chairman_ok else 0, result.chairman_latency,
                    result.chairman_prompt_tokens, result.chairman_completion_tokens,
                    result.chairman_error, result.started_at, result.finished_at,
                ),
            )
            run_id = int(cur.lastrowid)
            for a in result.stage1:
                conn.execute(
                    """INSERT INTO stage1_answers
                       (run_id, model_key, label, family, answer, ok, latency,
                        prompt_tokens, completion_tokens, error)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (run_id, a.model_key, a.label, a.family, a.answer, 1 if a.ok else 0,
                     a.latency, a.prompt_tokens, a.completion_tokens, a.error),
                )
            for r in result.stage2:
                conn.execute(
                    """INSERT INTO stage2_reviews
                       (run_id, model_key, label, raw, ranking_json, parse_ok, latency,
                        prompt_tokens, completion_tokens, error)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (run_id, r.model_key, r.label, r.raw,
                     json.dumps(r.ranking) if r.ranking is not None else None,
                     1 if r.parse_ok else 0, r.latency, r.prompt_tokens,
                     r.completion_tokens, r.error),
                )
            return run_id

    def list_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT id, created_at, question, preset, chairman, search_enabled,
                          chairman_ok, final_answer
                   FROM runs ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run is None:
                return None
            out = dict(run)
            out["search_results"] = json.loads(out.get("search_results_json") or "[]")
            out["council_keys"] = json.loads(out.get("council_keys_json") or "[]")
            out["combined_ranking"] = json.loads(out.get("combined_ranking_json") or "[]")
            out["anon_map"] = json.loads(out.get("anon_map_json") or "{}")
            out["stage1"] = [dict(r) for r in conn.execute(
                "SELECT * FROM stage1_answers WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()]
            s2 = []
            for r in conn.execute(
                "SELECT * FROM stage2_reviews WHERE run_id = ? ORDER BY id", (run_id,)).fetchall():
                d = dict(r)
                d["ranking"] = json.loads(d["ranking_json"]) if d.get("ranking_json") else None
                s2.append(d)
            out["stage2"] = s2
            return out

    # ---- eval ----
    def create_eval_run(self, dataset: str, n_questions: int, notes: str = "") -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO eval_runs (created_at, dataset, n_questions, notes) VALUES (?,?,?,?)",
                (_now_iso(), dataset, n_questions, notes),
            )
            return int(cur.lastrowid)

    def save_eval_result(self, eval_run_id: int, row: Dict[str, Any]) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO eval_results
                   (eval_run_id, question_id, question, condition, subject, predicted, gold,
                    correct, latency, parse_fail_rate, raw_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    eval_run_id, row.get("question_id"), row.get("question"),
                    row.get("condition"), row.get("subject"), row.get("predicted"),
                    row.get("gold"), 1 if row.get("correct") else 0, row.get("latency"),
                    row.get("parse_fail_rate"), json.dumps(row.get("raw")) if row.get("raw") is not None else None,
                ),
            )
            return int(cur.lastrowid)

    def get_eval_results(self, eval_run_id: int) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_results WHERE eval_run_id = ? ORDER BY id", (eval_run_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def list_eval_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]


# =============================================================================================
# SQL Server skeleton — the "swap later" seam (kept here so the path is concrete, not hand-wavy)
# =============================================================================================
class SQLServerStorage(Storage):  # pragma: no cover - reference implementation, not wired up
    """Drop-in SQL Server backend. Implement against pyodbc, reusing the SAME method contract
    as SQLiteStorage. To switch the whole app over, change one line in app.py / eval.py:

        storage = SQLServerStorage(conn_str=os.environ["MSSQL_CONN_STR"])

    DDL differences vs SQLite:
        id INTEGER PRIMARY KEY          ->  id INT IDENTITY(1,1) PRIMARY KEY
        TEXT                            ->  NVARCHAR(MAX)
        REAL                            ->  FLOAT
        INTEGER (boolean 0/1)           ->  BIT
        json.dumps(...) into TEXT       ->  store into NVARCHAR(MAX) (or use native JSON funcs)
        cur.lastrowid                   ->  SELECT CAST(SCOPE_IDENTITY() AS INT)
    Parameter placeholders stay '?', so the INSERT/SELECT SQL is largely unchanged.
    """

    def __init__(self, conn_str: str):
        raise NotImplementedError(
            "SQLServerStorage is a documented seam. Install pyodbc, port the SQLiteStorage DDL "
            "using the type mapping in this docstring, and implement these methods against a "
            "pyodbc connection. The rest of the app is already backend-agnostic."
        )

    def init_schema(self) -> None: raise NotImplementedError
    def save_run(self, result): raise NotImplementedError
    def list_runs(self, limit: int = 50): raise NotImplementedError
    def get_run(self, run_id: int): raise NotImplementedError
    def create_eval_run(self, dataset: str, n_questions: int, notes: str = ""): raise NotImplementedError
    def save_eval_result(self, eval_run_id: int, row): raise NotImplementedError
    def get_eval_results(self, eval_run_id: int): raise NotImplementedError
    def list_eval_runs(self, limit: int = 50): raise NotImplementedError


def get_storage(path: str = "council.db") -> Storage:
    """Factory — the single place app.py / eval.py obtain a backend. Swap the body to return a
    SQLServerStorage to migrate everything at once."""
    return SQLiteStorage(path)
