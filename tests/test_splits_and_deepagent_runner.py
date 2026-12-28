"""Offline unit tests for HotpotQA split script, MCP ClientSession, and DeepAgentMCPRunner."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field

from harness_runtime.eval_hotpot import parse_prediction
from harness_runtime.graph_runner import DeepAgentHarnessConfig, DeepAgentMCPRunner
from harness_runtime.mcp_client import open_hotpot_mcp_client
from harness_runtime.schemas import AblationMode, FaultPlan, FaultRule, FaultType, RunBudget

SAMPLE_CONTEXT = [
    (
        "Eiffel Tower",
        [
            "The Eiffel Tower is a wrought-iron lattice tower located in France.",
            "It was built for the 1889 World's Fair.",
        ],
    ),
    (
        "France",
        [
            "France is a country in Western Europe whose capital is Paris.",
            "French is its official language.",
        ],
    ),
]


class _RoleScriptedChatModel(BaseChatModel):
    """Offline scripted chat model routing turns by bound tool names (supervisor vs researcher)."""

    supervisor_responses: list[AIMessage]
    researcher_responses: list[AIMessage]
    bound_tool_names: list[str] = Field(default_factory=list)
    counters: dict[str, int] = Field(default_factory=lambda: {"sup": 0, "res": 0})

    @property
    def _llm_type(self) -> str:
        return "role-scripted"

    def _next_msg(self) -> AIMessage:
        if "search_passages" in self.bound_tool_names:
            idx = min(self.counters["res"], len(self.researcher_responses) - 1)
            self.counters["res"] += 1
            return self.researcher_responses[idx].model_copy(update={"id": f"res_msg_{idx}"})
        idx = min(self.counters["sup"], len(self.supervisor_responses) - 1)
        self.counters["sup"] += 1
        return self.supervisor_responses[idx].model_copy(update={"id": f"sup_msg_{idx}"})

    def _generate(
        self,
        messages: Sequence[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next_msg())])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        names: list[str] = []
        for tool in tools:
            if isinstance(tool, dict):
                names.append(str(tool.get("name", "")))
            else:
                names.append(str(getattr(tool, "name", getattr(tool, "__name__", ""))))
        return self.model_copy(update={"bound_tool_names": names})


def _load_split_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_hotpot_splits.py"
    spec = importlib.util.spec_from_file_location("prepare_hotpot_splits", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_hotpot_splits_disjoint_and_stratified(tmp_path: Path) -> None:
    mod = _load_split_module()
    synthetic_rows: list[dict[str, Any]] = []
    for i in range(110):
        synthetic_rows.append(
            {
                "_id": f"b_{i:04d}",
                "type": "bridge",
                "question": f"Bridge Q{i}",
                "answer": "A",
                "supporting_facts": [],
                "context": [],
            }
        )
    for i in range(60):
        synthetic_rows.append(
            {
                "_id": f"c_{i:04d}",
                "type": "comparison",
                "question": f"Comp Q{i}",
                "answer": "yes",
                "supporting_facts": [],
                "context": [],
            }
        )

    src_json = tmp_path / "hotpot_dev_distractor_v1.json"
    src_json.write_text(json.dumps(synthetic_rows), encoding="utf-8")

    out_dir = tmp_path / "data"
    manifest_path = out_dir / "splits_manifest.json"
    manifest1 = mod.prepare_splits(src_json, out_dir, manifest_path, seed=42)
    manifest2 = mod.prepare_splits(src_json, out_dir, manifest_path, seed=42)

    assert manifest1 == manifest2
    assert manifest1["source_total_examples"] == 170
    assert manifest1["disjoint_verified"] is True

    dev_items = json.loads((out_dir / "dev_20.json").read_text(encoding="utf-8"))
    test_items = json.loads((out_dir / "test_120.json").read_text(encoding="utf-8"))
    assert len(dev_items) == 20
    assert len(test_items) == 120
    assert sum(1 for x in dev_items if x["type"] == "bridge") == 14
    assert sum(1 for x in dev_items if x["type"] == "comparison") == 6
    assert sum(1 for x in test_items if x["type"] == "bridge") == 80
    assert sum(1 for x in test_items if x["type"] == "comparison") == 40

    dev_ids = {x["_id"] for x in dev_items}
    test_ids = {x["_id"] for x in test_items}
    assert dev_ids.isdisjoint(test_ids)


def test_parse_prediction_extracts_answer_and_supporting_facts() -> None:
    raw = (
        "Based on the retrieved paragraphs:\n"
        "FINAL ANSWER: Paris\n"
        "SUPPORTING FACTS: Eiffel Tower [0]; France [0]"
    )
    ans, sp = parse_prediction(raw)
    assert ans == "Paris"
    assert sp == [("Eiffel Tower", 0), ("France", 0)]


@pytest.mark.asyncio
async def test_real_mcp_client_session_protocol_and_fault_recovery() -> None:
    plan = FaultPlan(
        seed=42,
        rules=[
            FaultRule(
                target="search_passages",
                fault_type=FaultType.TRANSIENT_TOOL_ERROR,
                trigger_calls=[1],
                message="simulated MCP 503",
            )
        ],
    )
    async with open_hotpot_mcp_client(SAMPLE_CONTEXT, fault_plan=plan) as client:
        names = await client.list_tool_names()
        assert {"search_passages", "read_passage"}.issubset(set(names))

        tools = client.build_langchain_tools(
            run_id="mcp_test",
            enable_recovery=True,
            max_retries=2,
            base_backoff_s=0.01,
        )
        search_tool = next(t for t in tools if t.name == "search_passages")
        read_tool = next(t for t in tools if t.name == "read_passage")

        search_out = await search_tool.ainvoke({"query": "Eiffel Tower France", "top_k": 2})
        assert "Eiffel Tower" in search_out
        assert client.stats.tool_errors == 1
        assert client.stats.tool_recoveries == 1

        read_out = await read_tool.ainvoke({"title": "France"})
        assert "[0] France is a country in Western Europe whose capital is Paris." in read_out


def _make_scripted_model() -> _RoleScriptedChatModel:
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
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
            AIMessage(
                content="FINAL ANSWER: Paris\nSUPPORTING FACTS: Eiffel Tower [0]; France [0]",
                usage_metadata={"input_tokens": 200, "output_tokens": 25, "total_tokens": 225},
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
                usage_metadata={"input_tokens": 90, "output_tokens": 20, "total_tokens": 110},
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
                usage_metadata={"input_tokens": 140, "output_tokens": 18, "total_tokens": 158},
            ),
            AIMessage(
                content="Eiffel Tower [0] is in France. France [0] says capital is Paris.",
                usage_metadata={"input_tokens": 180, "output_tokens": 22, "total_tokens": 202},
            ),
        ],
    )


@pytest.mark.asyncio
async def test_deepagent_mcp_runner_full_recovers_and_tracks_usage(tmp_path: Path) -> None:
    plan = FaultPlan(
        seed=42,
        rules=[
            FaultRule(
                target="search_passages",
                fault_type=FaultType.TRANSIENT_TOOL_ERROR,
                trigger_calls=[1],
                message="transient MCP error",
            ),
            FaultRule(
                target="researcher",
                fault_type=FaultType.EMPTY_RESPONSE,
                trigger_calls=[1],
                message="empty first subagent completion",
            ),
        ],
    )
    cfg = DeepAgentHarnessConfig(
        ablation=AblationMode.FULL,
        budget=RunBudget(
            max_tokens=5000,
            max_tool_calls=10,
            max_delegations=4,
            deadline_seconds=30.0,
        ),
        db_path=str(tmp_path / "full.sqlite3"),
        checkpoint_db_path=str(tmp_path / "full.checkpoints.sqlite3"),
        max_retries=2,
        base_backoff_s=0.01,
    )
    runner = DeepAgentMCPRunner("run_full_offline", _make_scripted_model(), cfg)
    try:
        outcome = await runner.arun(
            "Which city is the capital of the country where Eiffel Tower stands?",
            SAMPLE_CONTEXT,
            fault_plan=plan,
        )
        assert outcome.error_type is None
        assert outcome.delegated is True
        assert outcome.delegation_calls == 1
        assert outcome.mcp_tool_calls >= 3  # 1 failed search + 1 retried search + 1 read
        assert outcome.mcp_tool_recoveries == 1
        assert outcome.delegation_recoveries == 1
        assert outcome.recovered is True
        assert outcome.total_tokens > 0
        ans, sp = parse_prediction(outcome.final_text)
        assert ans == "Paris"
        assert ("France", 0) in sp
    finally:
        runner.close()


@pytest.mark.asyncio
async def test_deepagent_mcp_runner_base_clean_tracks_real_delegation(tmp_path: Path) -> None:
    cfg = DeepAgentHarnessConfig(
        ablation=AblationMode.BASE,
        budget=RunBudget(
            max_tokens=5000,
            max_tool_calls=10,
            max_delegations=4,
            deadline_seconds=30.0,
        ),
        db_path=str(tmp_path / "base.sqlite3"),
        checkpoint_db_path=str(tmp_path / "base.checkpoints.sqlite3"),
    )
    runner = DeepAgentMCPRunner("run_base_offline", _make_scripted_model(), cfg)
    try:
        outcome = await runner.arun(
            "Which city is the capital of the country where Eiffel Tower stands?",
            SAMPLE_CONTEXT,
        )
        assert outcome.error_type is None
        assert outcome.delegated is True
        assert outcome.mcp_tool_calls == 2
        assert outcome.total_tokens > 0
        ans, _ = parse_prediction(outcome.final_text)
        assert ans == "Paris"
    finally:
        runner.close()
