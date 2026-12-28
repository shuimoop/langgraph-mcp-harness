"""Reliable subtask delegation with idempotent recovery and control-flow passthrough."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from harness_runtime.budget import BudgetExhaustedError, BudgetReservation, SharedBudgetManager
from harness_runtime.schemas import DelegationResult, TaskStatus

_CONTROL_FLOW_NAMES = frozenset(
    {"GraphInterrupt", "NodeInterrupt", "ParentCommand", "GraphBubbleUp"}
)


class TransientDelegationError(RuntimeError):
    """Explicitly retryable failure raised by a delegated worker."""


class SubtaskOutput(BaseModel):
    """Normalized return payload from a delegated subagent worker."""

    content: str
    input_tokens: int = 0
    output_tokens: int = 0


def is_langgraph_control_flow(exc: BaseException) -> bool:
    """Return True if `exc` is asyncio cancellation or a LangGraph control-flow signal."""
    if isinstance(exc, asyncio.CancelledError):
        return True
    try:
        from langgraph import errors as lg_errors

        for attr in ("GraphBubbleUp", "GraphInterrupt", "NodeInterrupt", "ParentCommand"):
            cls = getattr(lg_errors, attr, None)
            if isinstance(cls, type) and isinstance(exc, cls):
                return True
    except ImportError:
        pass
    return type(exc).__name__ in _CONTROL_FLOW_NAMES


def _normalize_worker_output(raw: SubtaskOutput | str | dict[str, Any]) -> SubtaskOutput:
    if isinstance(raw, SubtaskOutput):
        return raw
    if isinstance(raw, str):
        return SubtaskOutput(content=raw)
    if isinstance(raw, dict):
        return SubtaskOutput(
            content=str(raw.get("content", "")),
            input_tokens=int(raw.get("input_tokens", 0)),
            output_tokens=int(raw.get("output_tokens", 0)),
        )
    raise TypeError(f"Unsupported subtask output type: {type(raw).__name__}")


class ReliableDelegationExecutor:
    """Executes subtasks with bounded retries, timeouts, idempotency, and failure isolation."""

    def __init__(
        self,
        db_path: str | Path,
        budget_manager: SharedBudgetManager | None = None,
        *,
        max_retries: int = 2,
        base_backoff_s: float = 0.05,
        default_timeout_s: float = 30.0,
        enable_recovery: bool = True,
        enable_budget: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_manager = budget_manager
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.default_timeout_s = default_timeout_s
        self.enable_recovery = enable_recovery
        self.enable_budget = enable_budget
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS delegation_results (
                idempotency_key TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                status TEXT NOT NULL,
                content TEXT NOT NULL,
                attempts INTEGER NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                elapsed_ms REAL NOT NULL,
                error_type TEXT,
                updated_at REAL NOT NULL
            );
            """
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _load_succeeded(self, idempotency_key: str) -> DelegationResult | None:
        row = self._conn.execute(
            "SELECT * FROM delegation_results WHERE idempotency_key = ? AND status = ?",
            (idempotency_key, TaskStatus.SUCCEEDED.value),
        ).fetchone()
        if row is None:
            return None
        return DelegationResult(
            task_id=str(row["task_id"]),
            idempotency_key=str(row["idempotency_key"]),
            status=TaskStatus(row["status"]),
            content=str(row["content"]),
            attempts=int(row["attempts"]),
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            elapsed_ms=float(row["elapsed_ms"]),
            error_type=row["error_type"],
        )

    def _save_result(self, result: DelegationResult) -> None:
        self._conn.execute(
            """
            INSERT INTO delegation_results (
                idempotency_key, task_id, status, content, attempts,
                input_tokens, output_tokens, elapsed_ms, error_type, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(idempotency_key) DO UPDATE SET
                task_id = excluded.task_id,
                status = excluded.status,
                content = excluded.content,
                attempts = excluded.attempts,
                input_tokens = excluded.input_tokens,
                output_tokens = excluded.output_tokens,
                elapsed_ms = excluded.elapsed_ms,
                error_type = excluded.error_type,
                updated_at = excluded.updated_at
            """,
            (
                result.idempotency_key,
                result.task_id,
                result.status.value,
                result.content,
                result.attempts,
                result.input_tokens,
                result.output_tokens,
                result.elapsed_ms,
                result.error_type,
                time.time(),
            ),
        )

    async def execute(
        self,
        *,
        task_id: str,
        idempotency_key: str,
        worker: Callable[[int], Awaitable[SubtaskOutput | str | dict[str, Any]]],
        reserved_tokens: int = 500,
        timeout_seconds: float | None = None,
        retryable_exceptions: tuple[type[Exception], ...] = (
            TransientDelegationError,
            ConnectionError,
            RuntimeError,
        ),
    ) -> DelegationResult:
        """Run `worker(attempt)` with idempotent checkpoint recovery and failure isolation."""
        if self.enable_recovery:
            cached = self._load_succeeded(idempotency_key)
            if cached is not None:
                return cached

        reservation: BudgetReservation | None = None
        if self.enable_budget and self.budget_manager is not None:
            try:
                reservation = await self.budget_manager.reserve(
                    idempotency_key,
                    tokens=reserved_tokens,
                    delegations=1,
                )
            except BudgetExhaustedError:
                result = DelegationResult(
                    task_id=task_id,
                    idempotency_key=idempotency_key,
                    status=TaskStatus.BUDGET_EXHAUSTED,
                    error_type="budget_exhausted",
                )
                self._save_result(result)
                return result

        started = time.monotonic()
        max_attempts = 1 + (self.max_retries if self.enable_recovery else 0)
        requested_timeout = self.default_timeout_s if timeout_seconds is None else timeout_seconds

        for attempt in range(1, max_attempts + 1):
            effective_timeout = requested_timeout
            if self.enable_budget and self.budget_manager is not None:
                effective_timeout = min(
                    effective_timeout, self.budget_manager.remaining().deadline_remaining_s
                )
            if effective_timeout <= 0.0:
                if reservation is not None and self.budget_manager is not None:
                    await self.budget_manager.release(reservation.reservation_id)
                result = DelegationResult(
                    task_id=task_id,
                    idempotency_key=idempotency_key,
                    status=TaskStatus.TIMED_OUT,
                    attempts=attempt - 1,
                    elapsed_ms=(time.monotonic() - started) * 1000.0,
                    error_type="deadline_exceeded",
                )
                self._save_result(result)
                return result

            try:
                raw_output = await asyncio.wait_for(worker(attempt), timeout=effective_timeout)
            except BaseException as exc:
                if is_langgraph_control_flow(exc):
                    if reservation is not None and self.budget_manager is not None:
                        await self.budget_manager.release(reservation.reservation_id)
                    raise
                if isinstance(exc, TimeoutError):
                    if reservation is not None and self.budget_manager is not None:
                        await self.budget_manager.release(reservation.reservation_id)
                    result = DelegationResult(
                        task_id=task_id,
                        idempotency_key=idempotency_key,
                        status=TaskStatus.TIMED_OUT,
                        attempts=attempt,
                        elapsed_ms=(time.monotonic() - started) * 1000.0,
                        error_type="timeout",
                    )
                    self._save_result(result)
                    return result

                if isinstance(exc, retryable_exceptions) and attempt < max_attempts:
                    await asyncio.sleep(self.base_backoff_s * (2 ** (attempt - 1)))
                    continue

                if reservation is not None and self.budget_manager is not None:
                    await self.budget_manager.release(reservation.reservation_id)
                result = DelegationResult(
                    task_id=task_id,
                    idempotency_key=idempotency_key,
                    status=TaskStatus.FAILED,
                    attempts=attempt,
                    elapsed_ms=(time.monotonic() - started) * 1000.0,
                    error_type=type(exc).__name__,
                )
                self._save_result(result)
                return result

            parsed = _normalize_worker_output(raw_output)
            elapsed_ms = (time.monotonic() - started) * 1000.0

            if not parsed.content or not parsed.content.strip():
                if self.enable_recovery and attempt < max_attempts:
                    await asyncio.sleep(self.base_backoff_s * (2 ** (attempt - 1)))
                    continue
                if reservation is not None and self.budget_manager is not None:
                    if parsed.input_tokens + parsed.output_tokens > 0:
                        await self.budget_manager.settle(
                            reservation.reservation_id,
                            actual_input_tokens=parsed.input_tokens,
                            actual_output_tokens=parsed.output_tokens,
                        )
                    else:
                        await self.budget_manager.release(reservation.reservation_id)
                result = DelegationResult(
                    task_id=task_id,
                    idempotency_key=idempotency_key,
                    status=TaskStatus.FAILED,
                    content="",
                    attempts=attempt,
                    input_tokens=parsed.input_tokens,
                    output_tokens=parsed.output_tokens,
                    elapsed_ms=elapsed_ms,
                    error_type="empty_response",
                )
                self._save_result(result)
                return result

            if reservation is not None and self.budget_manager is not None:
                await self.budget_manager.settle(
                    reservation.reservation_id,
                    actual_input_tokens=parsed.input_tokens,
                    actual_output_tokens=parsed.output_tokens,
                )
            result = DelegationResult(
                task_id=task_id,
                idempotency_key=idempotency_key,
                status=TaskStatus.SUCCEEDED,
                content=parsed.content.strip(),
                attempts=attempt,
                input_tokens=parsed.input_tokens,
                output_tokens=parsed.output_tokens,
                elapsed_ms=elapsed_ms,
                error_type=None,
            )
            self._save_result(result)
            return result

        raise RuntimeError("Unreachable delegation loop termination.")
