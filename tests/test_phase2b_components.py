"""Offline unit tests for Phase 2B SLA budget guard, crash-resume idempotency, and analyzer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from harness_runtime.eval_hotpot import HotpotExample
from harness_runtime.graph_runner import DeepAgentHarnessConfig, DeepAgentMCPRunner
from harness_runtime.schemas import AblationMode, RunBudget


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_script(name: str) -> Any:
    return _load_module(Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py", name)


_SPLITS_TEST_MOD = _load_module(
    Path(__file__).resolve().parent / "test_splits_and_deepagent_runner.py",
    "_splits_test_mod",
)
SAMPLE_CONTEXT = _SPLITS_TEST_MOD.SAMPLE_CONTEXT
_RoleScriptedChatModel = _SPLITS_TEST_MOD._RoleScriptedChatModel


def _heavy_scripted_model() -> _RoleScriptedChatModel:
    """Scripted model consuming ~700 tokens per researcher call to test SLA overrun & guard."""
    return _RoleScriptedChatModel(
        supervisor_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Find where Eiffel Tower stands and its capital.",
                            "subagent_type": "researcher",
                        },
                        "id": "call_sup_1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 300, "output_tokens": 50, "total_tokens": 350},
            ),
            AIMessage(
                content="FINAL ANSWER: Paris\nSUPPORTING FACTS: Eiffel Tower [0]; France [0]",
                usage_metadata={"input_tokens": 350, "output_tokens": 50, "total_tokens": 400},
            ),
        ],
        researcher_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_passages",
                        "args": {"query": "Eiffel Tower France", "top_k": 2},
                        "id": "call_res_1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 400, "output_tokens": 50, "total_tokens": 450},
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_passage",
                        "args": {"title": "France"},
                        "id": "call_res_2",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 500, "output_tokens": 50, "total_tokens": 550},
            ),
            AIMessage(
                content="Eiffel Tower [0] is in France. France [0] says capital is Paris.",
                usage_metadata={"input_tokens": 600, "output_tokens": 50, "total_tokens": 650},
            ),
        ],
    )


@pytest.mark.asyncio
async def test_sla_budget_overrun_vs_controlled_degradation(tmp_path: Path) -> None:
    # Tight 1200-token SLA: base runs unguarded and records budget_overrun=True;
    # budget_only degrades mid-researcher via _BudgetGuardMiddleware to curb spend.
    tight_budget = RunBudget(
        max_tokens=1200,
        max_tool_calls=10,
        max_delegations=4,
        deadline_seconds=30.0,
    )
    base_cfg = DeepAgentHarnessConfig(
        ablation=AblationMode.BASE,
        budget=tight_budget,
        db_path=str(tmp_path / "base.sqlite3"),
        checkpoint_db_path=str(tmp_path / "base.ckpt.sqlite3"),
        reserve_tokens_per_delegation=500,
    )
    base_runner = DeepAgentMCPRunner("sla_base", _heavy_scripted_model(), base_cfg)
    try:
        base_out = await base_runner.arun("Where is Eiffel Tower?", SAMPLE_CONTEXT)
        assert base_out.error_type is None
        assert base_out.budget_overrun is True
        assert base_out.budget_degraded is False
        assert base_out.total_tokens > 1200
    finally:
        base_runner.close()

    bud_cfg = DeepAgentHarnessConfig(
        ablation=AblationMode.BUDGET_ONLY,
        budget=tight_budget,
        db_path=str(tmp_path / "bud.sqlite3"),
        checkpoint_db_path=str(tmp_path / "bud.ckpt.sqlite3"),
        reserve_tokens_per_delegation=500,
    )
    bud_runner = DeepAgentMCPRunner("sla_bud", _heavy_scripted_model(), bud_cfg)
    try:
        bud_out = await bud_runner.arun("Where is Eiffel Tower?", SAMPLE_CONTEXT)
        assert bud_out.error_type is None
        assert bud_out.budget_degraded is True
        assert bud_out.total_tokens < base_out.total_tokens
    finally:
        bud_runner.close()


@pytest.mark.asyncio
async def test_crash_resume_base_duplicates_while_full_skips(tmp_path: Path) -> None:
    cr_mod = _load_script("run_crash_resume_eval")
    example = HotpotExample(
        qid="q_cr_1",
        question="Which city is the capital of the country where Eiffel Tower stands?",
        answer="Paris",
        question_type="bridge",
        supporting_facts=[("Eiffel Tower", 0), ("France", 0)],
        context=SAMPLE_CONTEXT,
    )
    budget = RunBudget(
        max_tokens=5000,
        max_tool_calls=12,
        max_delegations=4,
        deadline_seconds=30.0,
    )

    # Full mode: Stage 2 resumes from AsyncSqliteSaver and hits SQLite idempotency cache.
    full_rec = await cr_mod.run_single_crash_resume(
        0,
        example,
        mode=AblationMode.FULL,
        model_client=_heavy_scripted_model(),
        db_dir=tmp_path / "full_dbs",
        budget=budget,
    )
    assert full_rec["stage1_crashed"] is True
    assert full_rec["stage2_error"] is None
    assert full_rec["duplicate_subagent_calls"] == 0
    assert full_rec["duplicate_mcp_calls"] == 0
    assert full_rec["extra_tokens_wasted"] == 0
    assert full_rec["budget_ledger_consistent"] is True
    assert full_rec["pred_answer"] == "Paris"

    # Base mode: Stage 2 has no idempotency cache so it re-executes researcher + MCP tools.
    base_model = _RoleScriptedChatModel(
        supervisor_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Find where Eiffel Tower stands and its capital.",
                            "subagent_type": "researcher",
                        },
                        "id": "call_sup_1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
            AIMessage(
                content="FINAL ANSWER: Paris\nSUPPORTING FACTS: Eiffel Tower [0]; France [0]",
                usage_metadata={"input_tokens": 200, "output_tokens": 25, "total_tokens": 225},
            ),
        ],
        researcher_responses=[
            # Stage 1 researcher turns
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_passages",
                        "args": {"query": "Eiffel Tower", "top_k": 2},
                        "id": "call_res_s1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content="Eiffel Tower is in France, capital Paris.",
                usage_metadata={"input_tokens": 150, "output_tokens": 20, "total_tokens": 170},
            ),
            # Stage 2 duplicate researcher turns
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_passages",
                        "args": {"query": "Eiffel Tower", "top_k": 2},
                        "id": "call_res_s2",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content="Eiffel Tower is in France, capital Paris.",
                usage_metadata={"input_tokens": 150, "output_tokens": 20, "total_tokens": 170},
            ),
        ],
    )
    base_rec = await cr_mod.run_single_crash_resume(
        0,
        example,
        mode=AblationMode.BASE,
        model_client=base_model,
        db_dir=tmp_path / "base_dbs",
        budget=budget,
    )
    assert base_rec["stage1_crashed"] is True
    assert base_rec["stage2_error"] is None
    assert base_rec["duplicate_subagent_calls"] == 1
    assert base_rec["duplicate_mcp_calls"] >= 1
    assert base_rec["extra_tokens_wasted"] > 0
    assert base_rec["budget_ledger_consistent"] is False
    assert base_rec["pred_answer"] == "Paris"


def test_analyze_phase2b_bootstrap_and_type_slices(tmp_path: Path) -> None:
    ana_mod = _load_script("analyze_phase2b")
    for mode, fault in ana_mod.ARMS:
        rows = []
        for i in range(10):
            qtype = "bridge" if i < 6 else "comparison"
            is_good = mode in ("recovery_only", "full") or fault == "clean"
            rows.append(
                {
                    "idx": i,
                    "qid": f"q_{i}",
                    "question_type": qtype,
                    "metrics": {
                        "em": 1.0 if is_good else 0.0,
                        "f1": 1.0 if is_good else 0.2,
                        "sp_f1": 0.5,
                        "joint_f1": 0.5 if is_good else 0.1,
                    },
                    "outcome": {
                        "total_tokens": 4200 if mode in ("budget_only", "full") else 5600,
                        "elapsed_s": 5.0,
                        "mcp_tool_calls": 2,
                        "delegated": True,
                        "recovered": fault == "fault" and mode in ("recovery_only", "full"),
                        "budget_overrun": mode not in ("budget_only", "full"),
                        "budget_degraded": mode in ("budget_only", "full"),
                        "duplicate_exec": False,
                    },
                    "error_type": None,
                }
            )
        (tmp_path / f"{mode}_{fault}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows),
            encoding="utf-8",
        )

    report = ana_mod.analyze_phase2b(tmp_path, n_resamples=500, seed=0)
    assert len(report["arms"]) == 8
    assert report["arms"]["full_fault"]["tokens_per_correct_em"] == 4200.0
    assert report["by_question_type"]["bridge"]["full_fault"]["n_examples"] == 6
    assert report["by_question_type"]["comparison"]["full_fault"]["n_examples"] == 4
    diff = report["paired_bootstrap"]["fault:full_minus_base"]["answer_f1"]
    assert diff["mean_diff"] == pytest.approx(0.8, abs=1e-4)
    assert diff["significant_95"] is True
