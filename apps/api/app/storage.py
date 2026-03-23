from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rl_atlas_core.schemas import RunStatus


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class RunStore(ABC):
    @abstractmethod
    def init_schema(self) -> None:
        ...

    @abstractmethod
    def create_run(self, run_id: str, config_json: str, env_id: str, algo_id: str, seed: int) -> None:
        ...

    @abstractmethod
    def get_run(self, run_id: str) -> dict[str, Any] | None:
        ...

    @abstractmethod
    def claim_next_queued_run(self) -> dict[str, Any] | None:
        ...

    @abstractmethod
    def update_run_status(self, run_id: str, status: RunStatus, error_message: str | None = None) -> None:
        ...

    @abstractmethod
    def update_progress(self, run_id: str, step: int, episode: int) -> None:
        ...

    @abstractmethod
    def store_metrics_summary(
        self,
        run_id: str,
        mean_reward: float,
        std_reward: float,
        last_reward: float,
        last_episode_len: int,
    ) -> None:
        ...

    @abstractmethod
    def add_artifact(self, run_id: str, kind: str, path: str) -> None:
        ...

    @abstractmethod
    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        ...


class SQLiteRunStore(RunStore):
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    env_id TEXT NOT NULL,
                    algo_id TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    config_json TEXT NOT NULL,
                    error_message TEXT,
                    step INTEGER NOT NULL DEFAULT 0,
                    episode INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS metrics_summary (
                    run_id TEXT PRIMARY KEY,
                    mean_reward REAL NOT NULL,
                    std_reward REAL NOT NULL,
                    last_reward REAL NOT NULL,
                    last_episode_len INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(id)
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(id)
                );
                """
            )

    def create_run(self, run_id: str, config_json: str, env_id: str, algo_id: str, seed: int) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (id, created_at, updated_at, status, env_id, algo_id, seed, config_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, now, now, RunStatus.QUEUED.value, env_id, algo_id, seed, config_json),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            summary = conn.execute(
                "SELECT * FROM metrics_summary WHERE run_id = ?", (run_id,)
            ).fetchone()
            result["metrics_summary"] = dict(summary) if summary is not None else None
            return result

    def claim_next_queued_run(self) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE status = ?
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (RunStatus.QUEUED.value,),
                ).fetchone()
                if row is None:
                    conn.commit()
                    return None

                now = utc_now()
                conn.execute(
                    "UPDATE runs SET status = ?, updated_at = ? WHERE id = ?",
                    (RunStatus.RUNNING.value, now, row["id"]),
                )
                conn.commit()
                claimed = dict(row)
                claimed["status"] = RunStatus.RUNNING.value
                return claimed

    def update_run_status(self, run_id: str, status: RunStatus, error_message: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?, updated_at = ?, error_message = ?
                WHERE id = ?
                """,
                (status.value, utc_now(), error_message, run_id),
            )

    def update_progress(self, run_id: str, step: int, episode: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET step = ?, episode = ?, updated_at = ? WHERE id = ?",
                (step, episode, utc_now(), run_id),
            )

    def store_metrics_summary(
        self,
        run_id: str,
        mean_reward: float,
        std_reward: float,
        last_reward: float,
        last_episode_len: int,
    ) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics_summary (run_id, mean_reward, std_reward, last_reward, last_episode_len, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    mean_reward = excluded.mean_reward,
                    std_reward = excluded.std_reward,
                    last_reward = excluded.last_reward,
                    last_episode_len = excluded.last_episode_len,
                    updated_at = excluded.updated_at
                """,
                (run_id, mean_reward, std_reward, last_reward, last_episode_len, now),
            )

    def add_artifact(self, run_id: str, kind: str, path: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO artifacts (run_id, kind, path, created_at) VALUES (?, ?, ?, ?)",
                (run_id, kind, path, utc_now()),
            )

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT kind, path, created_at FROM artifacts WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            return [dict(row) for row in rows]


class MySQLRunStore(RunStore):
    def __init__(self, db_url: str):
        self.db_url = db_url

    def init_schema(self) -> None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def create_run(self, run_id: str, config_json: str, env_id: str, algo_id: str, seed: int) -> None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def claim_next_queued_run(self) -> dict[str, Any] | None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def update_run_status(self, run_id: str, status: RunStatus, error_message: str | None = None) -> None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def update_progress(self, run_id: str, step: int, episode: int) -> None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def store_metrics_summary(
        self,
        run_id: str,
        mean_reward: float,
        std_reward: float,
        last_reward: float,
        last_episode_len: int,
    ) -> None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def add_artifact(self, run_id: str, kind: str, path: str) -> None:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError("MySQL adapter scaffolded but not activated in v1.")


def build_store(db_url: str) -> RunStore:
    if db_url.startswith("sqlite:///"):
        db_path = Path(db_url.replace("sqlite:///", "", 1))
        store = SQLiteRunStore(db_path)
        store.init_schema()
        return store

    if db_url.startswith("mysql://") or db_url.startswith("mysql+pymysql://"):
        return MySQLRunStore(db_url)

    raise ValueError(f"Unsupported DB URL: {db_url}")


def serialize_run_config(config_dict: dict[str, Any]) -> str:
    return json.dumps(config_dict, sort_keys=True)
