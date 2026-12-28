"""Atomic shared budget manager backed by asyncio.Lock and SQLite."""

from __future__ import annotations

import asyncio
import sqlite3
import time
import uuid
from pathlib import Path

from pydantic import BaseModel

from harness_runtime.schemas import RunBudget


class BudgetExhaustedError(RuntimeError):
    """Raised when a reservation would exceed remaining tokens, calls, delegations, or deadline."""


class BudgetReservation(BaseModel):
    """Handle returned by `SharedBudgetManager.reserve`."""

    reservation_id: str
    run_id: str
    idempotency_key: str
    reserved_tokens: int
    tool_calls: int
    delegations: int
    status: str = "reserved"
    reused: bool = False


class BudgetSnapshot(BaseModel):
    """Point-in-time view of remaining budget capacity."""

    tokens: int
    tool_calls: int
    delegations: int
    deadline_remaining_s: float


class SharedBudgetManager:
    """Thread/coroutine-safe persistent budget ledger for parent + subagent runs."""

    def __init__(self, run_id: str, budget: RunBudget, db_path: str | Path) -> None:
        self.run_id = run_id
        self.budget = budget
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._started_at = time.monotonic()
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
            CREATE TABLE IF NOT EXISTS budget_ledger (
                run_id TEXT NOT NULL,
                reservation_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL,
                reserved_tokens INTEGER NOT NULL,
                actual_input_tokens INTEGER NOT NULL DEFAULT 0,
                actual_output_tokens INTEGER NOT NULL DEFAULT 0,
                tool_calls INTEGER NOT NULL DEFAULT 0,
                delegations INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE(run_id, idempotency_key)
            );
            """
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _used_totals(self) -> tuple[int, int, int]:
        row = self._conn.execute(
            """
            SELECT
                COALESCE(SUM(
                    CASE
                        WHEN status = 'reserved' THEN reserved_tokens
                        WHEN status = 'settled' THEN actual_input_tokens + actual_output_tokens
                        ELSE 0
                    END
                ), 0) AS used_tokens,
                COALESCE(
                    SUM(CASE WHEN status IN ('reserved', 'settled') THEN tool_calls ELSE 0 END),
                    0
                ) AS used_tool_calls,
                COALESCE(
                    SUM(CASE WHEN status IN ('reserved', 'settled') THEN delegations ELSE 0 END),
                    0
                ) AS used_delegations
            FROM budget_ledger
            WHERE run_id = ?
            """,
            (self.run_id,),
        ).fetchone()
        return int(row["used_tokens"]), int(row["used_tool_calls"]), int(row["used_delegations"])

    def remaining(self) -> BudgetSnapshot:
        """Return currently available tokens, tool calls, delegations, and deadline seconds."""
        used_tokens, used_tools, used_delegations = self._used_totals()
        elapsed = time.monotonic() - self._started_at
        deadline_left = max(0.0, self.budget.deadline_seconds - elapsed)
        return BudgetSnapshot(
            tokens=max(0, self.budget.max_tokens - used_tokens),
            tool_calls=max(0, self.budget.max_tool_calls - used_tools),
            delegations=max(0, self.budget.max_delegations - used_delegations),
            deadline_remaining_s=deadline_left,
        )

    def is_settled(self, idempotency_key: str) -> bool:
        """Return True if `idempotency_key` has already been settled for this run."""
        row = self._conn.execute(
            "SELECT status FROM budget_ledger WHERE run_id = ? AND idempotency_key = ?",
            (self.run_id, idempotency_key),
        ).fetchone()
        return row is not None and row["status"] == "settled"

    async def reserve(
        self,
        idempotency_key: str,
        *,
        tokens: int = 0,
        tool_calls: int = 0,
        delegations: int = 0,
    ) -> BudgetReservation:
        """Atomically reserve budget or return an existing active/settled entry."""
        if tokens < 0 or tool_calls < 0 or delegations < 0:
            raise ValueError("Budget reservation amounts must be non-negative.")

        async with self._lock:
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    """
                    SELECT reservation_id, reserved_tokens, tool_calls, delegations, status
                    FROM budget_ledger
                    WHERE run_id = ? AND idempotency_key = ?
                    """,
                    (self.run_id, idempotency_key),
                ).fetchone()

                if existing is not None and existing["status"] in ("settled", "reserved"):
                    self._conn.execute("COMMIT;")
                    return BudgetReservation(
                        reservation_id=existing["reservation_id"],
                        run_id=self.run_id,
                        idempotency_key=idempotency_key,
                        reserved_tokens=int(existing["reserved_tokens"]),
                        tool_calls=int(existing["tool_calls"]),
                        delegations=int(existing["delegations"]),
                        status=str(existing["status"]),
                        reused=True,
                    )

                deadline_left = self.budget.deadline_seconds - (time.monotonic() - self._started_at)
                if deadline_left <= 0.0:
                    raise BudgetExhaustedError("Run deadline exceeded.")

                used_tokens, used_tools, used_delegations = self._used_totals()
                if used_tokens + tokens > self.budget.max_tokens:
                    raise BudgetExhaustedError(
                        f"Token budget exhausted: used={used_tokens}, requested={tokens}, "
                        f"max={self.budget.max_tokens}"
                    )
                if used_tools + tool_calls > self.budget.max_tool_calls:
                    raise BudgetExhaustedError(
                        f"Tool call budget exhausted: used={used_tools}, requested={tool_calls}, "
                        f"max={self.budget.max_tool_calls}"
                    )
                if used_delegations + delegations > self.budget.max_delegations:
                    raise BudgetExhaustedError(
                        f"Delegation budget exhausted: used={used_delegations}, "
                        f"requested={delegations}, max={self.budget.max_delegations}"
                    )

                if existing is not None and existing["status"] == "released":
                    res_id = str(existing["reservation_id"])
                    self._conn.execute(
                        """
                        UPDATE budget_ledger
                        SET reserved_tokens = ?, tool_calls = ?, delegations = ?,
                            actual_input_tokens = 0, actual_output_tokens = 0,
                            status = 'reserved', updated_at = ?
                        WHERE reservation_id = ?
                        """,
                        (tokens, tool_calls, delegations, now, res_id),
                    )
                else:
                    res_id = f"res_{uuid.uuid4().hex[:12]}"
                    self._conn.execute(
                        """
                        INSERT INTO budget_ledger (
                            run_id, reservation_id, idempotency_key, reserved_tokens,
                            actual_input_tokens, actual_output_tokens, tool_calls,
                            delegations, status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 0, 0, ?, ?, 'reserved', ?, ?)
                        """,
                        (
                            self.run_id,
                            res_id,
                            idempotency_key,
                            tokens,
                            tool_calls,
                            delegations,
                            now,
                            now,
                        ),
                    )

                self._conn.execute("COMMIT;")
                return BudgetReservation(
                    reservation_id=res_id,
                    run_id=self.run_id,
                    idempotency_key=idempotency_key,
                    reserved_tokens=tokens,
                    tool_calls=tool_calls,
                    delegations=delegations,
                    status="reserved",
                    reused=False,
                )
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    async def settle(
        self,
        reservation_id: str,
        *,
        actual_input_tokens: int,
        actual_output_tokens: int,
        tool_calls: int | None = None,
        delegations: int | None = None,
    ) -> None:
        """Finalize a reservation with actual usage (idempotent if already settled)."""
        if actual_input_tokens < 0 or actual_output_tokens < 0:
            raise ValueError("Actual token counts must be non-negative.")

        async with self._lock:
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    """
                    SELECT status, tool_calls, delegations
                    FROM budget_ledger
                    WHERE reservation_id = ?
                    """,
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown reservation_id: {reservation_id}")
                if row["status"] == "settled":
                    self._conn.execute("COMMIT;")
                    return
                if row["status"] != "reserved":
                    raise RuntimeError(f"Cannot settle reservation in status={row['status']}")

                final_tools = int(row["tool_calls"]) if tool_calls is None else tool_calls
                final_delegations = int(row["delegations"]) if delegations is None else delegations
                self._conn.execute(
                    """
                    UPDATE budget_ledger
                    SET actual_input_tokens = ?, actual_output_tokens = ?,
                        tool_calls = ?, delegations = ?, status = 'settled', updated_at = ?
                    WHERE reservation_id = ?
                    """,
                    (
                        actual_input_tokens,
                        actual_output_tokens,
                        final_tools,
                        final_delegations,
                        now,
                        reservation_id,
                    ),
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    async def release(self, reservation_id: str) -> None:
        """Release an unsettled reservation so its held capacity returns to the pool."""
        async with self._lock:
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT status FROM budget_ledger WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None or row["status"] != "reserved":
                    self._conn.execute("COMMIT;")
                    return
                self._conn.execute(
                    """
                    UPDATE budget_ledger
                    SET status = 'released', updated_at = ?
                    WHERE reservation_id = ?
                    """,
                    (now, reservation_id),
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
