"""Two-stage real crash-and-resume idempotency evaluation over AsyncSqliteSaver.

Metric definition (key-level SQLite comparison):
- `stage1_completed_keys`: idempotency keys persisted/completed during Stage 1 before crash.
- `duplicate_key_subagent_calls`: Stage 2 executions whose `idempotency_key` overlaps
  `stage1_completed_keys` (drives `duplicate_exec_rate`).
- `legitimate_new_hop_calls`: Stage 2 executions for brand-new `idempotency_key`s triggered
  after hitting the Stage 1 cache (e.g., a legitimate 2nd-hop multi-hop query `d2`).
- Note on historical Phase 2B archive (`PHASE2B_SUMMARY.json`): the original run used a
  conservative coarse check (`stage2_executed_subagent_calls > 0`) that reported 3/30 (10%)
  on `full`; direct SQLite audit verified those 3 cases were legitimate `d2` hops with
  0/30 (0.0%) Stage-1 key re-executions and 30/30 (100%) ledger consistency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from harness_runtime.eval_hotpot import (
    HotpotExample,
    load_hotpot_distractor,
    parse_prediction,
    score_hotpot_example,
)
from harness_runtime.graph_runner import (
    DeepAgentHarnessConfig,
    DeepAgentMCPRunner,
    build_chat_model,
)
from harness_runtime.schemas import AblationMode, RunBudget, TaskStatus


def _load_persisted_completed_keys(db_path: Path, run_id: str) -> dict[str, int]:
    """Read `{idempotency_key: total_tokens}` for succeeded delegations persisted in SQLite."""
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "delegation_results" not in tables:
            return {}
        rows = conn.execute(
            """
            SELECT idempotency_key, input_tokens, output_tokens
            FROM delegation_results
            WHERE idempotency_key LIKE ? AND status = ?
            """,
            (f"{run_id}:researcher:%", TaskStatus.SUCCEEDED.value),
        ).fetchall()
    finally:
        conn.close()
    return {
        str(r["idempotency_key"]): int(r["input_tokens"]) + int(r["output_tokens"]) for r in rows
    }


def _check_budget_ledger_consistency(
    db_path: Path,
    run_id: str,
    stage1_key_tokens: dict[str, int],
    *,
    mode: AblationMode,
    duplicate_key_subagent_calls: int,
) -> bool:
    """Verify persistent SQLite budget ledger prevented duplicate charging across restart."""
    if mode != AblationMode.FULL:
        return duplicate_key_subagent_calls == 0
    if not db_path.exists() or not stage1_key_tokens:
        return False
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT idempotency_key, actual_input_tokens, actual_output_tokens, status
            FROM budget_ledger
            WHERE run_id = ? AND idempotency_key LIKE ?
            """,
            (run_id, f"{run_id}:researcher:%"),
        ).fetchall()
    finally:
        conn.close()
    if len(rows) == 0:
        return False
    settled = [r for r in rows if r["status"] == "settled"]
    if len(settled) != len(rows):
        return False
    settled_by_key = {
        str(r["idempotency_key"]): int(r["actual_input_tokens"]) + int(r["actual_output_tokens"])
        for r in settled
    }
    if duplicate_key_subagent_calls != 0:
        return False
    # Every Stage-1 completed key must appear once in budget_ledger with exact Stage-1 token spend
    # (additional Stage-2 keys from legitimate new hops are allowed as separate settled rows).
    return all(settled_by_key.get(k) == tok for k, tok in stage1_key_tokens.items())


async def run_single_crash_resume(
    idx: int,
    ex: HotpotExample,
    *,
    mode: AblationMode,
    model_client: Any,
    db_dir: Path,
    budget: RunBudget,
    tool_timeout_s: float = 2.5,
    subagent_timeout_s: float = 35.0,
    recursion_limit: int = 24,
) -> dict[str, Any]:
    """Run Stage 1 (crash after 1st delegation) + Stage 2 (resume from AsyncSqliteSaver)."""
    run_id = f"cr_{mode.value}_{idx:03d}_{ex.qid[:8]}"
    db_path = db_dir / f"{run_id}.sqlite3"
    ckpt_path = db_dir / f"{run_id}.checkpoints.sqlite3"
    cfg = DeepAgentHarnessConfig(
        ablation=mode,
        budget=budget,
        db_path=str(db_path),
        checkpoint_db_path=str(ckpt_path),
        tool_timeout_s=tool_timeout_s,
        subagent_timeout_s=subagent_timeout_s,
        recursion_limit=recursion_limit,
    )

    # Stage 1: execute until first researcher delegation completes, then simulate crash.
    runner1 = DeepAgentMCPRunner(run_id=run_id, model=model_client, config=cfg)
    try:
        out1 = await runner1.arun(
            question=ex.question,
            context=ex.context,
            thread_id=run_id,
            crash_after_first_delegation=True,
        )
    finally:
        runner1.close()

    stage1_crashed = out1.error_type == "SimulatedProcessCrashError"
    stage1_subagent_tokens = sum(
        int(d.get("input_tokens", 0)) + int(d.get("output_tokens", 0))
        for d in out1.delegation_results
    )
    stage1_persisted_tokens = _load_persisted_completed_keys(db_path, run_id)
    stage1_key_tokens: dict[str, int] = dict(stage1_persisted_tokens)
    for d in out1.delegation_results:
        key = str(d.get("idempotency_key", ""))
        if key and d.get("status") == TaskStatus.SUCCEEDED.value and key not in stage1_key_tokens:
            stage1_key_tokens[key] = int(d.get("input_tokens", 0)) + int(d.get("output_tokens", 0))
    stage1_completed_keys = sorted(stage1_key_tokens.keys())
    stage1_key_set = set(stage1_completed_keys)

    # Stage 2: fresh runner instance resuming the exact same thread_id from disk checkpoint.
    runner2 = DeepAgentMCPRunner(run_id=run_id, model=model_client, config=cfg)
    try:
        out2 = await runner2.arun(
            question=ex.question,
            context=ex.context,
            thread_id=run_id,
            resume_from_checkpoint=True,
        )
    finally:
        runner2.close()

    # Compare Stage-2 actually executed keys against Stage-1 completed idempotency keys.
    stage2_executed_entries = [
        d
        for d in out2.delegation_results
        if not d.get("cache_hit", False)
        and d.get("status") != TaskStatus.BUDGET_EXHAUSTED.value
        and d.get("idempotency_key")
    ]
    stage2_executed_keys = (
        list(out2.executed_subagent_keys)
        if out2.executed_subagent_keys
        else [str(d["idempotency_key"]) for d in stage2_executed_entries]
    )
    stage2_cache_hit_keys = [
        str(d["idempotency_key"])
        for d in out2.delegation_results
        if d.get("cache_hit", False) and d.get("idempotency_key")
    ]

    duplicate_key_subagent_calls = sum(1 for k in stage2_executed_keys if k in stage1_key_set)
    legitimate_new_hop_calls = sum(1 for k in stage2_executed_keys if k not in stage1_key_set)
    duplicate_key_entries = [
        d for d in stage2_executed_entries if str(d.get("idempotency_key", "")) in stage1_key_set
    ]

    if duplicate_key_subagent_calls == 0:
        dup_mcp_calls = 0
        extra_tokens_wasted = 0
    else:
        dup_mcp_calls = out2.mcp_tool_calls if legitimate_new_hop_calls == 0 else max(
            0, round(out2.mcp_tool_calls * duplicate_key_subagent_calls / len(stage2_executed_keys))
        )
        extra_tokens_wasted = sum(
            int(d.get("input_tokens", 0)) + int(d.get("output_tokens", 0))
            for d in duplicate_key_entries
        )
        if extra_tokens_wasted == 0:
            extra_tokens_wasted = out2.total_tokens

    pred_answer, pred_sp = parse_prediction(out2.final_text)
    metrics = score_hotpot_example(pred_answer, ex.answer, pred_sp, ex.supporting_facts)
    ledger_consistent = _check_budget_ledger_consistency(
        db_path,
        run_id,
        stage1_key_tokens,
        mode=mode,
        duplicate_key_subagent_calls=duplicate_key_subagent_calls,
    )

    return {
        "idx": idx,
        "qid": ex.qid,
        "question_type": ex.question_type,
        "question": ex.question,
        "gold_answer": ex.answer,
        "pred_answer": pred_answer,
        "pred_sp": pred_sp,
        "raw_final_text": out2.final_text,
        "metrics": metrics.model_dump(),
        "stage1_crashed": stage1_crashed,
        "stage1_completed_keys": stage1_completed_keys,
        "stage1_tokens": out1.total_tokens,
        "stage1_subagent_tokens": stage1_subagent_tokens,
        "stage1_mcp_calls": out1.mcp_tool_calls,
        "stage2_tokens": out2.total_tokens,
        "stage2_executed_subagent_calls": out2.executed_subagent_calls,
        "stage2_executed_keys": stage2_executed_keys,
        "stage2_cache_hit_keys": stage2_cache_hit_keys,
        "stage2_delegation_calls": out2.delegation_calls,
        "stage2_mcp_calls": out2.mcp_tool_calls,
        "duplicate_key_subagent_calls": duplicate_key_subagent_calls,
        "legitimate_new_hop_calls": legitimate_new_hop_calls,
        "duplicate_subagent_calls": duplicate_key_subagent_calls,
        "duplicate_mcp_calls": dup_mcp_calls,
        "duplicate_exec": duplicate_key_subagent_calls > 0,
        "extra_tokens_wasted": extra_tokens_wasted,
        "total_tokens_combined": out1.total_tokens + out2.total_tokens,
        "budget_ledger_consistent": ledger_consistent,
        "stage1_error": out1.error_type,
        "stage2_error": out2.error_type,
        "stage2_error_message": out2.error_message,
        "elapsed_s": round(out1.elapsed_s + out2.elapsed_s, 3),
    }


async def run_crash_resume_arm(
    examples: list[HotpotExample],
    *,
    mode: AblationMode,
    model_client: Any,
    out_dir: Path,
    concurrency: int,
    budget: RunBudget,
) -> dict[str, Any]:
    """Run crash-resume evaluation across `examples` for one mode (`base` or `full`)."""
    db_dir = out_dir / "state_dbs" / f"crash_resume_{mode.value}"
    db_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"crash_resume_{mode.value}.jsonl"
    sem = asyncio.Semaphore(max(1, concurrency))
    started = time.monotonic()

    async def _wrapped(i: int, ex: HotpotExample) -> dict[str, Any]:
        async with sem:
            return await run_single_crash_resume(
                i,
                ex,
                mode=mode,
                model_client=model_client,
                db_dir=db_dir,
                budget=budget,
            )

    records = await asyncio.gather(*(_wrapped(i, ex) for i, ex in enumerate(examples)))
    wall_s = round(time.monotonic() - started, 3)

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = max(1, len(records))
    crashed_n = sum(1 for r in records if r["stage1_crashed"])
    dup_n = sum(1 for r in records if r["duplicate_exec"])
    consistent_n = sum(1 for r in records if r["budget_ledger_consistent"])
    err2_n = sum(1 for r in records if r["stage2_error"] is not None)
    return {
        "mode": mode.value,
        "metric_definition": (
            "idempotency_key_level_sqlite_match "
            "(separates Stage-1 duplicate key re-executions from legitimate Stage-2 new hops)"
        ),
        "n_examples": len(records),
        "stage1_crash_triggered": crashed_n,
        "answer_em": round(sum(r["metrics"]["em"] for r in records) / n, 4),
        "answer_f1": round(sum(r["metrics"]["f1"] for r in records) / n, 4),
        "joint_f1": round(sum(r["metrics"]["joint_f1"] for r in records) / n, 4),
        "duplicate_exec_rate": round(dup_n / n, 4),
        "total_duplicate_key_subagent_calls": sum(
            r["duplicate_key_subagent_calls"] for r in records
        ),
        "total_legitimate_new_hop_calls": sum(r["legitimate_new_hop_calls"] for r in records),
        "total_duplicate_subagent_calls": sum(r["duplicate_subagent_calls"] for r in records),
        "total_duplicate_mcp_calls": sum(r["duplicate_mcp_calls"] for r in records),
        "avg_extra_tokens_wasted": round(sum(r["extra_tokens_wasted"] for r in records) / n, 1),
        "total_extra_tokens_wasted": sum(r["extra_tokens_wasted"] for r in records),
        "avg_total_tokens_combined": round(
            sum(r["total_tokens_combined"] for r in records) / n, 1
        ),
        "budget_ledger_consistent_rate": round(consistent_n / n, 4),
        "stage2_error_count": err2_n,
        "wall_time_s": wall_s,
        "jsonl_path": str(jsonl_path),
    }


async def async_main(args: argparse.Namespace) -> None:
    examples = load_hotpot_distractor(args.split, max_examples=args.max_questions)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_client = build_chat_model(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=0.0,
        max_tokens=args.max_tokens,
        timeout=args.llm_timeout_s,
        disable_thinking=args.disable_thinking,
    )
    budget = RunBudget(
        max_tokens=args.budget_tokens,
        max_tool_calls=args.budget_tool_calls,
        max_delegations=args.budget_delegations,
        deadline_seconds=args.deadline_seconds,
    )
    summaries: dict[str, Any] = {}
    for mode_str in args.modes:
        mode = AblationMode(mode_str)
        summary = await run_crash_resume_arm(
            examples,
            mode=mode,
            model_client=model_client,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            budget=budget,
        )
        summaries[mode.value] = summary
        print(json.dumps(summary, ensure_ascii=False))

    out_summary = args.out_dir / "crash_resume_summary.json"
    out_summary.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crash-resume idempotency stress test.")
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["base", "full"], choices=["base", "full"])
    parser.add_argument("--max-questions", type=int, default=30)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase2b/crash_resume"))
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--budget-tokens", type=int, default=5000)
    parser.add_argument("--budget-tool-calls", type=int, default=12)
    parser.add_argument("--budget-delegations", type=int, default=4)
    parser.add_argument("--deadline-seconds", type=float, default=90.0)
    parser.add_argument("--llm-timeout-s", type=float, default=45.0)
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
