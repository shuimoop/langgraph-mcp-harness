"""Offline unit tests for HotpotQA MCP server, fault injection, and evaluation math."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness_runtime.eval_hotpot import (
    RunTelemetry,
    exact_match_score,
    f1_score,
    load_hotpot_distractor,
    paired_bootstrap_ci,
    score_hotpot_example,
    summarize_ablation_run,
)
from harness_runtime.mcp_server import create_hotpot_mcp_server
from harness_runtime.schemas import FaultPlan, FaultRule, FaultType

SYNTHETIC_HOTPOT = [
    {
        "_id": "q1",
        "question": "Which city is the capital of the country where Eiffel Tower stands?",
        "answer": "Paris",
        "supporting_facts": [["Eiffel Tower", 0], ["France", 0]],
        "context": [
            [
                "Eiffel Tower",
                [
                    "The Eiffel Tower is a wrought-iron lattice tower located in France.",
                    "It was constructed for the 1889 World's Fair.",
                ],
            ],
            [
                "France",
                [
                    "France is a country in Western Europe whose capital is Paris.",
                    "Its official language is French.",
                ],
            ],
            [
                "Distractor Note",
                [
                    "This unrelated paragraph mentions bicycles and mountain trails.",
                ],
            ],
        ],
    }
]


@pytest.mark.asyncio
async def test_mcp_retrieval_and_no_answer_leakage() -> None:
    ex = SYNTHETIC_HOTPOT[0]
    context = [(title, sents) for title, sents in ex["context"]]
    service = create_hotpot_mcp_server(context=context)

    # Verify tools are registered on the official FastMCP instance.
    tools = await service.mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert {"search_passages", "read_passage"}.issubset(tool_names)

    # Search retrieves relevant passages and never exposes gold answer/supporting_facts metadata.
    hits = await service.search_passages("Eiffel Tower France", top_k=2)
    assert isinstance(hits, list)
    assert len(hits) == 2
    assert hits[0]["title"] == "Eiffel Tower"
    for hit in hits:
        assert "answer" not in hit
        assert "supporting_facts" not in hit

    passage = await service.read_passage("France")
    assert isinstance(passage, dict)
    assert passage["title"] == "France"
    assert "capital is Paris" in passage["text"]
    assert "supporting_facts" not in passage


@pytest.mark.asyncio
async def test_mcp_deterministic_fault_injection() -> None:
    context = [(title, sents) for title, sents in SYNTHETIC_HOTPOT[0]["context"]]
    plan = FaultPlan(
        seed=7,
        rules=[
            FaultRule(
                target="search_passages",
                fault_type=FaultType.TRANSIENT_TOOL_ERROR,
                trigger_calls=[1],
                message="injected 503",
            ),
            FaultRule(
                target="read_passage",
                fault_type=FaultType.EMPTY_RESPONSE,
                trigger_calls=[1],
            ),
        ],
    )
    service = create_hotpot_mcp_server(context=context, fault_plan=plan)

    with pytest.raises(RuntimeError, match="injected 503"):
        await service.search_passages("Eiffel Tower", top_k=1)
    # Second call succeeds normally.
    hits = await service.search_passages("Eiffel Tower", top_k=1)
    assert isinstance(hits, list) and hits[0]["title"] == "Eiffel Tower"

    # First read_passage returns injected empty response; second returns full passage.
    first_read = await service.read_passage("France")
    assert first_read == ""
    second_read = await service.read_passage("France")
    assert isinstance(second_read, dict) and second_read["title"] == "France"


def test_eval_hotpot_metrics_and_loader(tmp_path: Path) -> None:
    dataset_file = tmp_path / "hotpot_sample.json"
    dataset_file.write_text(json.dumps(SYNTHETIC_HOTPOT), encoding="utf-8")

    examples = load_hotpot_distractor(dataset_file)
    assert len(examples) == 1
    assert examples[0].qid == "q1"

    assert exact_match_score("The Paris!", "paris") == 1.0
    assert f1_score("yes", "no") == (0.0, 0.0, 0.0)

    metrics = score_hotpot_example(
        pred_answer="Paris",
        gold_answer="Paris",
        pred_sp=[("Eiffel Tower", 0), ("France", 0)],
        gold_sp=[("Eiffel Tower", 0), ("France", 0)],
    )
    assert metrics.em == 1.0
    assert metrics.f1 == 1.0
    assert metrics.sp_f1 == 1.0
    assert metrics.joint_f1 == 1.0

    partial = score_hotpot_example(
        pred_answer="Paris city",
        gold_answer="Paris",
        pred_sp=[("Eiffel Tower", 0)],
        gold_sp=[("Eiffel Tower", 0), ("France", 0)],
    )
    assert partial.em == 0.0
    assert 0.6 < partial.f1 < 0.7
    assert 0.6 < partial.sp_f1 < 0.7
    assert 0.0 < partial.joint_f1 < partial.f1

    summary = summarize_ablation_run(
        [
            RunTelemetry(qid="q1", metrics=metrics, delegated=True, recovered=True),
            RunTelemetry(qid="q2", metrics=partial, delegated=True, budget_overrun=True),
        ]
    )
    assert summary.n_examples == 2
    assert summary.delegation_rate == 1.0
    assert summary.recovery_rate == 0.5
    assert summary.budget_overrun_rate == 0.5
    assert summary.duplicate_exec_rate == 0.0


def test_paired_bootstrap_ci_math() -> None:
    baseline = {f"q{i}": 0.2 for i in range(20)}
    treatment = {f"q{i}": 0.8 for i in range(20)}
    boot = paired_bootstrap_ci(baseline, treatment, n_resamples=500, seed=123)
    assert boot.n_paired == 20
    assert abs(boot.mean_diff - 0.6) < 1e-9
    assert boot.ci_low > 0.5
    assert boot.ci_high <= 0.6 + 1e-9

    tie = paired_bootstrap_ci(baseline, baseline, n_resamples=500, seed=123)
    assert tie.mean_diff == 0.0
    assert tie.ci_low == 0.0
    assert tie.ci_high == 0.0
