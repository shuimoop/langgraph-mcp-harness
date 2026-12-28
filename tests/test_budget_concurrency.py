"""Offline unit tests for SharedBudgetManager concurrency, release, and SQLite recovery."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harness_runtime.budget import BudgetExhaustedError, SharedBudgetManager
from harness_runtime.schemas import RunBudget


@pytest.mark.asyncio
async def test_concurrent_competition_for_last_1000_tokens(tmp_path: Path) -> None:
    db_path = tmp_path / "budget.sqlite3"
    budget = RunBudget(
        max_tokens=1000,
        max_tool_calls=10,
        max_delegations=10,
        deadline_seconds=30.0,
    )
    mgr = SharedBudgetManager(run_id="run_race", budget=budget, db_path=db_path)
    try:
        results = await asyncio.gather(
            mgr.reserve("task_a", tokens=1000, delegations=1),
            mgr.reserve("task_b", tokens=1000, delegations=1),
            return_exceptions=True,
        )
        successes = [r for r in results if not isinstance(r, BaseException)]
        exhausted = [r for r in results if isinstance(r, BudgetExhaustedError)]
        assert len(successes) == 1
        assert len(exhausted) == 1
        assert mgr.remaining().tokens == 0
        assert mgr.remaining().delegations == 9
    finally:
        mgr.close()


@pytest.mark.asyncio
async def test_release_returns_capacity_after_cancellation(tmp_path: Path) -> None:
    db_path = tmp_path / "budget_release.sqlite3"
    budget = RunBudget(
        max_tokens=1000,
        max_tool_calls=5,
        max_delegations=2,
        deadline_seconds=30.0,
    )
    mgr = SharedBudgetManager(run_id="run_cancel", budget=budget, db_path=db_path)
    try:
        res = await mgr.reserve("task_1", tokens=800, tool_calls=2, delegations=1)
        assert mgr.remaining().tokens == 200
        assert mgr.remaining().tool_calls == 3
        assert mgr.remaining().delegations == 1

        await mgr.release(res.reservation_id)
        snap = mgr.remaining()
        assert snap.tokens == 1000
        assert snap.tool_calls == 5
        assert snap.delegations == 2

        # Re-reserving the released idempotency key succeeds cleanly.
        res2 = await mgr.reserve("task_1", tokens=600, tool_calls=1, delegations=1)
        assert not res2.reused
        assert mgr.remaining().tokens == 400
    finally:
        mgr.close()


@pytest.mark.asyncio
async def test_sqlite_restart_prevents_duplicate_charge(tmp_path: Path) -> None:
    db_path = tmp_path / "budget_restart.sqlite3"
    budget = RunBudget(
        max_tokens=1500,
        max_tool_calls=10,
        max_delegations=5,
        deadline_seconds=30.0,
    )
    mgr1 = SharedBudgetManager(run_id="run_persist", budget=budget, db_path=db_path)
    res = await mgr1.reserve("idem_step_1", tokens=600, delegations=1)
    await mgr1.settle(res.reservation_id, actual_input_tokens=250, actual_output_tokens=150)
    assert mgr1.remaining().tokens == 1100
    mgr1.close()

    # Simulate process restart reconnecting to the same SQLite ledger.
    mgr2 = SharedBudgetManager(run_id="run_persist", budget=budget, db_path=db_path)
    try:
        assert mgr2.is_settled("idem_step_1")
        assert mgr2.remaining().tokens == 1100
        assert mgr2.remaining().delegations == 4

        reused = await mgr2.reserve("idem_step_1", tokens=600, delegations=1)
        assert reused.reused is True
        assert reused.status == "settled"
        # Settling again is a no-op and never double-charges.
        await mgr2.settle(reused.reservation_id, actual_input_tokens=250, actual_output_tokens=150)
        assert mgr2.remaining().tokens == 1100
        assert mgr2.remaining().delegations == 4
    finally:
        mgr2.close()
