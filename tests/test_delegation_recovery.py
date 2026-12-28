"""Offline unit tests for ReliableDelegationExecutor and HarnessGraphRunner."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harness_runtime.budget import SharedBudgetManager
from harness_runtime.delegation import (
    ReliableDelegationExecutor,
    SubtaskOutput,
    TransientDelegationError,
)
from harness_runtime.graph_runner import HarnessGraphConfig, HarnessGraphRunner
from harness_runtime.schemas import AblationMode, RunBudget, TaskStatus


def _make_budget(max_tokens: int = 2000, deadline_seconds: float = 30.0) -> RunBudget:
    return RunBudget(
        max_tokens=max_tokens,
        max_tool_calls=10,
        max_delegations=5,
        deadline_seconds=deadline_seconds,
    )


@pytest.mark.asyncio
async def test_retry_recovers_after_first_transient_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "delegation_retry.sqlite3"
    mgr = SharedBudgetManager("run_retry", _make_budget(), db_path)
    executor = ReliableDelegationExecutor(db_path, mgr, max_retries=2, base_backoff_s=0.01)
    calls = 0

    async def flaky_worker(attempt: int) -> SubtaskOutput:
        nonlocal calls
        calls += 1
        if attempt == 1:
            raise TransientDelegationError("temporary network blip")
        return SubtaskOutput(content="Paris", input_tokens=120, output_tokens=30)

    try:
        result = await executor.execute(
            task_id="t1",
            idempotency_key="run_retry:t1",
            worker=flaky_worker,
            reserved_tokens=300,
        )
        assert result.status == TaskStatus.SUCCEEDED
        assert result.content == "Paris"
        assert result.attempts == 2
        assert calls == 2
        assert mgr.remaining().tokens == 1850
    finally:
        executor.close()
        mgr.close()


@pytest.mark.asyncio
async def test_timeout_returns_timed_out_and_releases_budget(tmp_path: Path) -> None:
    db_path = tmp_path / "delegation_timeout.sqlite3"
    mgr = SharedBudgetManager("run_to", _make_budget(), db_path)
    executor = ReliableDelegationExecutor(db_path, mgr, default_timeout_s=0.05)

    async def slow_worker(_attempt: int) -> str:
        await asyncio.sleep(1.0)
        return "too late"

    try:
        result = await executor.execute(
            task_id="t_slow",
            idempotency_key="run_to:t_slow",
            worker=slow_worker,
            reserved_tokens=500,
            timeout_seconds=0.05,
        )
        assert result.status == TaskStatus.TIMED_OUT
        assert result.error_type == "timeout"
        assert mgr.remaining().tokens == 2000
    finally:
        executor.close()
        mgr.close()


@pytest.mark.asyncio
async def test_empty_or_whitespace_response_is_failed_empty_response(tmp_path: Path) -> None:
    db_path = tmp_path / "delegation_empty.sqlite3"
    mgr = SharedBudgetManager("run_empty", _make_budget(), db_path)
    executor = ReliableDelegationExecutor(db_path, mgr)

    async def empty_worker(_attempt: int) -> SubtaskOutput:
        return SubtaskOutput(content="   \n\t  ", input_tokens=0, output_tokens=0)

    try:
        result = await executor.execute(
            task_id="t_empty",
            idempotency_key="run_empty:t_empty",
            worker=empty_worker,
            reserved_tokens=400,
        )
        assert result.status == TaskStatus.FAILED
        assert result.error_type == "empty_response"
        assert mgr.remaining().tokens == 2000
    finally:
        executor.close()
        mgr.close()


@pytest.mark.asyncio
async def test_idempotent_recovery_skips_completed_subtask(tmp_path: Path) -> None:
    db_path = tmp_path / "delegation_idem.sqlite3"
    mgr1 = SharedBudgetManager("run_idem", _make_budget(), db_path)
    exec1 = ReliableDelegationExecutor(db_path, mgr1)
    invocations = 0

    async def worker(_attempt: int) -> SubtaskOutput:
        nonlocal invocations
        invocations += 1
        return SubtaskOutput(content="Verified Answer", input_tokens=100, output_tokens=50)

    res1 = await exec1.execute(
        task_id="t1",
        idempotency_key="run_idem:t1",
        worker=worker,
        reserved_tokens=300,
    )
    assert res1.status == TaskStatus.SUCCEEDED
    assert invocations == 1
    exec1.close()
    mgr1.close()

    # Re-instantiate after simulated crash/restart.
    mgr2 = SharedBudgetManager("run_idem", _make_budget(), db_path)
    exec2 = ReliableDelegationExecutor(db_path, mgr2)
    try:
        res2 = await exec2.execute(
            task_id="t1",
            idempotency_key="run_idem:t1",
            worker=worker,
            reserved_tokens=300,
        )
        assert res2.status == TaskStatus.SUCCEEDED
        assert res2.content == "Verified Answer"
        assert invocations == 1  # Zero duplicate execution.
        assert mgr2.remaining().tokens == 1850  # Zero duplicate charge.
    finally:
        exec2.close()
        mgr2.close()


@pytest.mark.asyncio
async def test_langgraph_graph_interrupt_propagates_untouched(tmp_path: Path) -> None:
    from langgraph.errors import GraphInterrupt

    db_path = tmp_path / "delegation_interrupt.sqlite3"
    mgr = SharedBudgetManager("run_int", _make_budget(), db_path)
    executor = ReliableDelegationExecutor(db_path, mgr)

    async def interrupt_worker(_attempt: int) -> str:
        raise GraphInterrupt(())

    try:
        with pytest.raises(GraphInterrupt):
            await executor.execute(
                task_id="t_int",
                idempotency_key="run_int:t_int",
                worker=interrupt_worker,
                reserved_tokens=400,
            )
        # Budget reservation must be released when control-flow bubbles up.
        assert mgr.remaining().tokens == 2000
    finally:
        executor.close()
        mgr.close()


@pytest.mark.asyncio
async def test_graph_runner_offline_full_ablation_and_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "graph_runner.sqlite3"
    calls = 0

    async def fake_subagent(question: str, attempt: int) -> SubtaskOutput:
        nonlocal calls
        calls += 1
        if attempt == 1:
            raise TransientDelegationError("first try fails")
        return SubtaskOutput(content=f"Answer for: {question}", input_tokens=80, output_tokens=20)

    cfg = HarnessGraphConfig(
        ablation=AblationMode.FULL,
        budget=_make_budget(max_tokens=1000),
        db_path=str(db_path),
        max_retries=2,
    )
    runner = HarnessGraphRunner("graph_run_1", cfg, subagent_worker=fake_subagent)
    try:
        out = await runner.arun("Who directed Inception?")
        assert out["final_answer"] == "Answer for: Who directed Inception?"
        assert calls == 2
        assert runner.budget_manager.remaining().tokens == 900

        # Re-running the same run_id uses the persisted idempotent result without re-calling worker.
        out2 = await runner.arun("Who directed Inception?", thread_id="graph_run_1_resume")
        assert out2["final_answer"] == "Answer for: Who directed Inception?"
        assert calls == 2
    finally:
        runner.close()


@pytest.mark.asyncio
async def test_crash_resume_key_level_hits_d1_cache_and_allows_legitimate_d2_hop(
    tmp_path: Path,
) -> None:
    """Stage 1 completes d1 then crashes; Stage 2 hits d1 cache and runs new-key d2."""
    import importlib.util
    import sqlite3
    import sys

    from langchain_core.messages import AIMessage

    from harness_runtime.eval_hotpot import HotpotExample

    root = Path(__file__).resolve().parents[1]

    def _load(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    cr_mod = _load(root / "scripts" / "run_crash_resume_eval.py", "_cr_key_level_mod")
    splits_mod = _load(
        root / "tests" / "test_splits_and_deepagent_runner.py",
        "_splits_key_level_mod",
    )

    model = splits_mod._RoleScriptedChatModel(
        supervisor_responses=[
            # Stage 1 (Turn 1): dispatch Hop 1 (d1)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Hop 1: find which country the Eiffel Tower is in.",
                            "subagent_type": "researcher",
                        },
                        "id": "call_sup_d1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
            # Stage 2 (Turn 2, after d1 cache hit): dispatch brand-new Hop 2 (d2)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Hop 2: find the capital city of France.",
                            "subagent_type": "researcher",
                        },
                        "id": "call_sup_d2",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 180, "output_tokens": 35, "total_tokens": 215},
            ),
            # Stage 2 (Turn 3): final answer
            AIMessage(
                content="FINAL ANSWER: Paris\nSUPPORTING FACTS: Eiffel Tower [0]; France [0]",
                usage_metadata={"input_tokens": 240, "output_tokens": 30, "total_tokens": 270},
            ),
        ],
        researcher_responses=[
            # Stage 1 researcher execution for d1
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_passages",
                        "args": {"query": "Eiffel Tower", "top_k": 2},
                        "id": "call_res_d1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content="Eiffel Tower [0] is located in France.",
                usage_metadata={"input_tokens": 140, "output_tokens": 20, "total_tokens": 160},
            ),
            # Stage 2 researcher execution ONLY for brand-new d2 (d1 must hit SQLite cache!)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_passage",
                        "args": {"title": "France"},
                        "id": "call_res_d2",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 110, "output_tokens": 20, "total_tokens": 130},
            ),
            AIMessage(
                content="France [0] states that the capital is Paris.",
                usage_metadata={"input_tokens": 150, "output_tokens": 20, "total_tokens": 170},
            ),
        ],
    )

    example = HotpotExample(
        qid="q_two_hop_cr",
        question="Which city is the capital of the country where the Eiffel Tower stands?",
        answer="Paris",
        question_type="bridge",
        supporting_facts=[("Eiffel Tower", 0), ("France", 0)],
        context=splits_mod.SAMPLE_CONTEXT,
    )
    budget = RunBudget(
        max_tokens=5000,
        max_tool_calls=12,
        max_delegations=4,
        deadline_seconds=30.0,
    )
    db_dir = tmp_path / "cr_two_hop_dbs"
    rec = await cr_mod.run_single_crash_resume(
        0,
        example,
        mode=AblationMode.FULL,
        model_client=model,
        db_dir=db_dir,
        budget=budget,
    )

    assert rec["stage1_crashed"] is True
    assert rec["stage2_error"] is None
    assert len(rec["stage1_completed_keys"]) == 1
    assert rec["stage2_cache_hit_keys"] == rec["stage1_completed_keys"]
    assert rec["duplicate_key_subagent_calls"] == 0
    assert rec["legitimate_new_hop_calls"] == 1
    assert rec["duplicate_exec"] is False
    assert rec["duplicate_mcp_calls"] == 0
    assert rec["extra_tokens_wasted"] == 0
    assert rec["budget_ledger_consistent"] is True
    assert rec["pred_answer"] == "Paris"

    # Cross-check SQLite budget ledger directly: 2 distinct settled keys (d1 untouched + new d2).
    db_path = db_dir / "cr_full_000_q_two_ho.sqlite3"
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT idempotency_key, actual_input_tokens, actual_output_tokens, status "
            "FROM budget_ledger WHERE idempotency_key LIKE 'cr_full_000_q_two_ho:researcher:%'"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    assert all(r[3] == "settled" for r in rows)
    by_key = {r[0]: r[1] + r[2] for r in rows}
    d1_key = rec["stage1_completed_keys"][0]
    assert by_key[d1_key] == rec["stage1_subagent_tokens"]
