"""End-to-end HotpotQA evaluation CLI for `langgraph-mcp-harness`."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from harness_runtime.eval_hotpot import (
    HotpotExample,
    RunTelemetry,
    load_hotpot_distractor,
    parse_prediction,
    score_hotpot_example,
    summarize_ablation_run,
)
from harness_runtime.graph_runner import (
    DeepAgentHarnessConfig,
    DeepAgentMCPRunner,
    build_chat_model,
)
from harness_runtime.schemas import AblationMode, FaultPlan, FaultRule, FaultType, RunBudget


def build_fault_plan(example_idx: int, seed: int, fault_mode: str) -> FaultPlan:
    """Create a deterministic per-question FaultPlan shared identically across ablation arms."""
    if fault_mode == "clean":
        return FaultPlan(seed=seed, rules=[])
    if fault_mode != "fault":
        raise ValueError(f"Unsupported fault_mode: {fault_mode}")

    rules: list[FaultRule] = [
        # Every question's first MCP search fails transiently (simulates flaky retrieval server).
        FaultRule(
            target="search_passages",
            fault_type=FaultType.TRANSIENT_TOOL_ERROR,
            trigger_calls=[1],
            message="Injected deterministic transient MCP 503 error",
        ),
    ]
    # 1/3 of questions also hit an empty first subagent completion (#8328-style failure).
    if example_idx % 3 == 0:
        rules.append(
            FaultRule(
                target="researcher",
                fault_type=FaultType.EMPTY_RESPONSE,
                trigger_calls=[1],
                message="Injected empty subagent completion",
            )
        )
    # 1/4 of questions experience a controlled timeout delay on first `read_passage`.
    if example_idx % 4 == 1:
        rules.append(
            FaultRule(
                target="read_passage",
                fault_type=FaultType.TIMEOUT_DELAY,
                trigger_calls=[1],
                delay_seconds=3.5,
                message="Injected read_passage timeout delay",
            )
        )
    return FaultPlan(seed=seed + example_idx, rules=rules)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


async def run_arm(
    examples: list[HotpotExample],
    *,
    mode: AblationMode,
    fault_mode: str,
    model_client: Any,
    out_dir: Path,
    concurrency: int,
    seed: int,
    budget: RunBudget,
    tool_timeout_s: float,
    subagent_timeout_s: float,
    recursion_limit: int,
) -> dict[str, Any]:
    """Run one `(ablation_mode, fault_mode)` arm over `examples` and persist JSONL + summary."""
    arm_name = f"{mode.value}_{fault_mode}"
    arm_db_dir = out_dir / "state_dbs" / arm_name
    arm_db_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{arm_name}.jsonl"
    summary_path = out_dir / f"{arm_name}_summary.json"

    sem = asyncio.Semaphore(max(1, concurrency))
    arm_started = time.monotonic()

    async def _eval_one(idx: int, ex: HotpotExample) -> tuple[dict[str, Any], RunTelemetry]:
        async with sem:
            run_id = f"{arm_name}_{idx:03d}_{ex.qid[:8]}"
            db_path = arm_db_dir / f"{run_id}.sqlite3"
            ckpt_path = arm_db_dir / f"{run_id}.checkpoints.sqlite3"
            fault_plan = build_fault_plan(idx, seed=seed, fault_mode=fault_mode)
            cfg = DeepAgentHarnessConfig(
                ablation=mode,
                budget=budget,
                db_path=str(db_path),
                checkpoint_db_path=str(ckpt_path),
                tool_timeout_s=tool_timeout_s,
                subagent_timeout_s=subagent_timeout_s,
                recursion_limit=recursion_limit,
            )
            runner = DeepAgentMCPRunner(run_id=run_id, model=model_client, config=cfg)
            tb_tail: str | None = None
            try:
                outcome = await runner.arun(
                    question=ex.question,
                    context=ex.context,
                    fault_plan=fault_plan,
                    thread_id=run_id,
                )
            except Exception as exc:  # noqa: BLE001
                tb_tail = traceback.format_exc()[-600:]
                outcome = None
                err_type = type(exc).__name__
                err_msg = str(exc)[:500]
            finally:
                runner.close()

            if outcome is None:
                metrics = score_hotpot_example("", ex.answer, [], ex.supporting_facts)
                record = {
                    "idx": idx,
                    "qid": ex.qid,
                    "question_type": ex.question_type,
                    "question": ex.question,
                    "gold_answer": ex.answer,
                    "gold_sp": ex.supporting_facts,
                    "pred_answer": "",
                    "pred_sp": [],
                    "raw_final_text": "",
                    "metrics": metrics.model_dump(),
                    "outcome": None,
                    "error_type": err_type,
                    "error_message": err_msg,
                    "traceback_tail": tb_tail,
                }
                tel = RunTelemetry(qid=ex.qid, metrics=metrics)
                return record, tel

            pred_answer, pred_sp = parse_prediction(outcome.final_text)
            metrics = score_hotpot_example(pred_answer, ex.answer, pred_sp, ex.supporting_facts)
            record = {
                "idx": idx,
                "qid": ex.qid,
                "question_type": ex.question_type,
                "question": ex.question,
                "gold_answer": ex.answer,
                "gold_sp": ex.supporting_facts,
                "pred_answer": pred_answer,
                "pred_sp": pred_sp,
                "raw_final_text": outcome.final_text,
                "metrics": metrics.model_dump(),
                "outcome": outcome.model_dump(),
                "error_type": outcome.error_type,
                "error_message": outcome.error_message,
            }
            tel = RunTelemetry(
                qid=ex.qid,
                metrics=metrics,
                delegated=outcome.delegated,
                recovered=outcome.recovered,
                budget_overrun=outcome.budget_overrun,
                duplicate_exec=outcome.duplicate_exec,
            )
            return record, tel

    pairs = await asyncio.gather(*(_eval_one(i, ex) for i, ex in enumerate(examples)))
    records = [p[0] for p in pairs]
    telemetries = [p[1] for p in pairs]
    wall_s = round(time.monotonic() - arm_started, 3)

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    agg = summarize_ablation_run(telemetries)
    sp_f1_avg = sum(t.metrics.sp_f1 for t in telemetries) / max(1, len(telemetries))
    tokens_list = [
        int(r["outcome"]["total_tokens"]) for r in records if r.get("outcome") is not None
    ]
    latencies = [float(r["outcome"]["elapsed_s"]) for r in records if r.get("outcome") is not None]
    mcp_calls = [
        int(r["outcome"]["mcp_tool_calls"]) for r in records if r.get("outcome") is not None
    ]
    error_counts = Counter(
        str(r["error_type"]) for r in records if r.get("error_type") is not None
    )

    budget_degraded_count = sum(
        1 for r in records if r.get("outcome") is not None and r["outcome"].get("budget_degraded")
    )
    summary: dict[str, Any] = {
        "arm": arm_name,
        "mode": mode.value,
        "fault_mode": fault_mode,
        "n_examples": agg.n_examples,
        "answer_em": round(agg.em, 4),
        "answer_f1": round(agg.f1, 4),
        "sp_f1": round(sp_f1_avg, 4),
        "joint_f1": round(agg.joint_f1, 4),
        "delegation_rate": round(agg.delegation_rate, 4),
        "recovery_rate": round(agg.recovery_rate, 4),
        "budget_overrun_rate": round(agg.budget_overrun_rate, 4),
        "budget_degraded_rate": round(budget_degraded_count / max(1, agg.n_examples), 4),
        "duplicate_exec_rate": round(agg.duplicate_exec_rate, 4),
        "avg_tokens": round(sum(tokens_list) / max(1, len(tokens_list)), 1),
        "avg_mcp_tool_calls": round(sum(mcp_calls) / max(1, len(mcp_calls)), 2),
        "p95_latency_s": round(_percentile(latencies, 0.95), 3),
        "wall_time_s": wall_s,
        "error_count": sum(error_counts.values()),
        "error_breakdown": dict(error_counts),
        "jsonl_path": str(jsonl_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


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

    summaries: list[dict[str, Any]] = []
    for mode_str in args.modes:
        mode = AblationMode(mode_str)
        summary = await run_arm(
            examples,
            mode=mode,
            fault_mode=args.fault_mode,
            model_client=model_client,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            seed=args.seed,
            budget=budget,
            tool_timeout_s=args.tool_timeout_s,
            subagent_timeout_s=args.subagent_timeout_s,
            recursion_limit=args.recursion_limit,
        )
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False))

    combined_path = args.out_dir / f"combined_{args.fault_mode}.json"
    combined_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HotpotQA evaluation over deepagents + MCP.")
    parser.add_argument("--split", type=Path, required=True, help="Split JSON path (e.g. dev_20)")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["base", "full"],
        choices=[m.value for m in AblationMode],
    )
    parser.add_argument("--fault-mode", choices=["clean", "fault"], default="clean")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/dev20"))
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument(
        "--disable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send enable_thinking=False via extra_body for Qwen3 models.",
    )
    parser.add_argument("--budget-tokens", type=int, default=5000)
    parser.add_argument(
        "--budget-tool-calls",
        "--max-tool-calls",
        dest="budget_tool_calls",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--budget-delegations",
        "--max-delegations",
        dest="budget_delegations",
        type=int,
        default=4,
    )
    parser.add_argument("--deadline-seconds", type=float, default=90.0)
    parser.add_argument(
        "--tool-timeout-s",
        "--tool-timeout",
        dest="tool_timeout_s",
        type=float,
        default=2.5,
    )
    parser.add_argument(
        "--subagent-timeout-s",
        "--subagent-timeout",
        dest="subagent_timeout_s",
        type=float,
        default=35.0,
    )
    parser.add_argument("--llm-timeout-s", type=float, default=45.0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--recursion-limit", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
