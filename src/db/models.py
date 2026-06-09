"""SQLite database schema and async CRUD operations."""

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

import aiosqlite

from src.config import get_settings


class ExperimentStatus(str, Enum):
    """Status of an experiment run."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


class ExperimentRecord:
    """Represents an experiment group (a run of all 4 approaches)."""

    def __init__(
        self,
        experiment_id: str,
        task_description: str,
        status: ExperimentStatus = ExperimentStatus.PENDING,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.experiment_id = experiment_id
        self.task_description = task_description
        self.status = status
        self.created_at = created_at or _now()
        self.updated_at = updated_at or _now()
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "task_description": self.task_description,
            "status": self.status.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": json.dumps(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentRecord":
        return cls(
            experiment_id=d["experiment_id"],
            task_description=d["task_description"],
            status=ExperimentStatus(d["status"]),
            created_at=d.get("created_at"),
            updated_at=d.get("updated_at"),
            metadata=json.loads(d.get("metadata", "{}")),
        )


class ResultRecord:
    """Represents a single experiment result within an experiment group."""

    def __init__(
        self,
        result_id: str,
        experiment_id: str,
        approach: str,
        status: ExperimentStatus = ExperimentStatus.PENDING,
        metrics: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ):
        self.result_id = result_id
        self.experiment_id = experiment_id
        self.approach = approach
        self.status = status
        self.metrics = metrics or {}
        self.error_message = error_message
        self.started_at = started_at
        self.completed_at = completed_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "experiment_id": self.experiment_id,
            "approach": self.approach,
            "status": self.status.value,
            "metrics": json.dumps(self.metrics),
            "error_message": self.error_message,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ResultRecord":
        return cls(
            result_id=d["result_id"],
            experiment_id=d["experiment_id"],
            approach=d["approach"],
            status=ExperimentStatus(d["status"]),
            metrics=json.loads(d.get("metrics", "{}")),
            error_message=d.get("error_message"),
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
        )


class Database:
    """Async SQLite database manager for experiment results."""

    _instance_cache: Dict[str, "Database"] = {}
    _connections: Dict[str, aiosqlite.Connection] = {}

    def __new__(cls, db_path: Optional[str] = None):
        path = db_path or get_settings().database_path
        if path not in cls._instance_cache:
            instance = super().__new__(cls)
            instance.db_path = path
            cls._instance_cache[path] = instance
        return cls._instance_cache[path]

    def __init__(self, db_path: Optional[str] = None):
        pass  # Initialization happens in __new__

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        return conn

    async def initialize(self) -> None:
        """Create tables if they don't exist."""
        conn = await self._connect()
        try:
            await conn.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    task_description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS results (
                    result_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    approach TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    metrics TEXT DEFAULT '{}',
                    error_message TEXT,
                    started_at TEXT,
                    completed_at TEXT,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                );

                CREATE INDEX IF NOT EXISTS idx_results_experiment_id
                    ON results(experiment_id);
            """)
            await conn.commit()
        finally:
            await conn.close()

    async def create_experiment(self, task_description: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Create a new experiment group and return its ID."""
        experiment_id = str(uuid.uuid4())
        record = ExperimentRecord(
            experiment_id=experiment_id,
            task_description=task_description,
            metadata=metadata or {},
        )
        conn = await self._connect()
        try:
            await conn.execute(
                "INSERT INTO experiments (experiment_id, task_description, status, created_at, updated_at, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.experiment_id,
                    record.task_description,
                    record.status.value,
                    record.created_at,
                    record.updated_at,
                    json.dumps(record.metadata or {}),
                ),
            )
            await conn.commit()
        finally:
            await conn.close()
        return experiment_id

    async def update_experiment_status(
        self, experiment_id: str, status: ExperimentStatus
    ) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "UPDATE experiments SET status = ?, updated_at = ? WHERE experiment_id = ?",
                (status.value, _now(), experiment_id),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_experiment(self, experiment_id: str) -> Optional[ExperimentRecord]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            return ExperimentRecord.from_dict(dict(row))
        finally:
            await conn.close()

    async def list_experiments(self, limit: int = 20) -> List[ExperimentRecord]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            rows = await cursor.fetchall()
            return [ExperimentRecord.from_dict(dict(r)) for r in rows]
        finally:
            await conn.close()

    async def create_result(
        self,
        experiment_id: str,
        approach: str,
    ) -> str:
        """Create a new result record and return its ID."""
        result_id = str(uuid.uuid4())
        record = ResultRecord(
            result_id=result_id,
            experiment_id=experiment_id,
            approach=approach,
        )
        conn = await self._connect()
        try:
            await conn.execute(
                "INSERT INTO results (result_id, experiment_id, approach, status, metrics, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.result_id,
                    record.experiment_id,
                    record.approach,
                    record.status.value,
                    json.dumps(record.metrics or {}),
                    _now(),
                ),
            )
            await conn.commit()
        finally:
            await conn.close()
        return result_id

    async def update_result(
        self,
        result_id: str,
        status: ExperimentStatus,
        metrics: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        conn = await self._connect()
        try:
            completed_at = _now() if status in (ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.TIMEOUT) else None
            await conn.execute(
                "UPDATE results SET status = ?, metrics = ?, error_message = ?, completed_at = ? "
                "WHERE result_id = ?",
                (
                    status.value,
                    json.dumps(metrics or {}),
                    error_message,
                    completed_at,
                    result_id,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_results(self, experiment_id: str) -> List[ResultRecord]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM results WHERE experiment_id = ? ORDER BY started_at",
                (experiment_id,),
            )
            rows = await cursor.fetchall()
            return [ResultRecord.from_dict(dict(r)) for r in rows]
        finally:
            await conn.close()

    async def get_result(self, result_id: str) -> Optional[ResultRecord]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM results WHERE result_id = ?", (result_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            return ResultRecord.from_dict(dict(row))
        finally:
            await conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()