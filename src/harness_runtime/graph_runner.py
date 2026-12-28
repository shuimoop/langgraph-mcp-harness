"""LangGraph + deepagents runner with 2x2 ablation switches and SqliteSaver checkpointer."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from harness_runtime.budget import BudgetExhaustedError, SharedBudgetManager
from harness_runtime.context_guard import ContextGuard, ContextGuardConfig
from harness_runtime.delegation import (
    ReliableDelegationExecutor,
    SubtaskOutput,
    TransientDelegationError,
    is_langgraph_control_flow,
)
from harness_runtime.mcp_client import MCPCallStats, open_hotpot_mcp_client
from harness_runtime.mcp_server import FaultInjector
from harness_runtime.schemas import AblationMode, DelegationResult, FaultPlan, RunBudget, TaskStatus

SUPERVISOR_SYSTEM_PROMPT = """You are a multi-hop QA supervisor coordinating a researcher subagent.
You do NOT have direct search or document-reading tools.
For every question, you MUST call the `task` tool with `subagent_type="researcher"` to retrieve
evidence from the corpus before answering. Break multi-hop questions into clear sub-queries.
Do NOT guess without delegating first.

When you have gathered enough evidence (or if a budget limit prevents further calls), stop calling
tools and respond in EXACTLY this two-line format:
FINAL ANSWER: <short exact answer, e.g. a name, date, yes, or no>
SUPPORTING FACTS: <Title 1> [<sent_idx>]; <Title 2> [<sent_idx>]"""

RESEARCHER_SYSTEM_PROMPT = """You are a focused retrieval subagent with two MCP tools:
- `search_passages(query, top_k=3)`: finds candidate paragraphs by title and snippet.
- `read_passage(title)`: reads a paragraph with numbered sentences `[0]`, `[1]`, etc.

Use these tools to gather exact facts for the supervisor's request.
Return a concise summary with exact paragraph titles and 0-based sentence indices like `Title [0]`.
Do not fabricate facts not present in retrieved passages."""


class HarnessGraphConfig(BaseModel):
    """Runtime switches for the lightweight synthetic harness graph."""

    ablation: AblationMode = AblationMode.FULL
    budget: RunBudget = RunBudget(
        max_tokens=8000,
        max_tool_calls=12,
        max_delegations=4,
        deadline_seconds=60.0,
    )
    db_path: str = "harness_state.sqlite3"
    checkpoint_db_path: str | None = None
    max_retries: int = 2
    default_timeout_s: float = 30.0
    fault_plan: FaultPlan | None = None


class DeepAgentHarnessConfig(BaseModel):
    """Configuration for the real `create_deep_agent` + MCP + AsyncSqliteSaver runner."""

    ablation: AblationMode = AblationMode.FULL
    budget: RunBudget = RunBudget(
        max_tokens=16000,
        max_tool_calls=16,
        max_delegations=4,
        deadline_seconds=90.0,
    )
    db_path: str = "harness_runtime.sqlite3"
    checkpoint_db_path: str | None = None
    max_retries: int = 2
    base_backoff_s: float = 0.05
    subagent_timeout_s: float = 30.0
    tool_timeout_s: float = 10.0
    base_hard_timeout_s: float = 120.0
    recursion_limit: int = 24
    subagent_recursion_limit: int = 12
    reserve_tokens_per_delegation: int = 1500
    context_guard: ContextGuardConfig = Field(default_factory=ContextGuardConfig)


class DeepAgentRunOutcome(BaseModel):
    """Structured telemetry and final response produced by `DeepAgentMCPRunner`."""

    run_id: str
    ablation: AblationMode
    final_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    delegation_calls: int = 0
    executed_subagent_calls: int = 0
    executed_subagent_keys: list[str] = Field(default_factory=list)
    delegated: bool = False
    mcp_tool_calls: int = 0
    mcp_tool_errors: int = 0
    mcp_tool_retries: int = 0
    mcp_tool_recoveries: int = 0
    delegation_retries: int = 0
    delegation_recoveries: int = 0
    recovered: bool = False
    budget_denials: int = 0
    budget_degraded: bool = False
    budget_overrun: bool = False
    duplicate_exec: bool = False
    clipped_outputs: int = 0
    elapsed_s: float = 0.0
    error_type: str | None = None
    error_message: str | None = None
    delegation_results: list[dict[str, Any]] = Field(default_factory=list)
    mcp_events: list[dict[str, Any]] = Field(default_factory=list)


class HarnessState(TypedDict, total=False):
    """Minimal LangGraph state for offline synthetic harness execution."""

    question: str
    messages: list[dict[str, Any]]
    delegations: list[dict[str, Any]]
    final_answer: str


class UsageTelemetryCallback(AsyncCallbackHandler):
    """Read-only callback capturing real `usage_metadata` tokens across parent and subagents."""

    def __init__(self) -> None:
        self.llm_calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def snapshot(self) -> tuple[int, int]:
        return self.input_tokens, self.output_tokens

    async def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llm_calls += 1
        added_in = 0
        added_out = 0
        generations = getattr(response, "generations", None) or []
        for gen_list in generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg is not None else None
                if isinstance(usage, dict):
                    added_in += int(usage.get("input_tokens", 0) or 0)
                    added_out += int(usage.get("output_tokens", 0) or 0)
        if added_in == 0 and added_out == 0:
            llm_output = getattr(response, "llm_output", None)
            if isinstance(llm_output, dict):
                tok = llm_output.get("token_usage") or llm_output.get("usage") or {}
                if isinstance(tok, dict):
                    added_in = int(tok.get("prompt_tokens", tok.get("input_tokens", 0)) or 0)
                    added_out = int(tok.get("completion_tokens", tok.get("output_tokens", 0)) or 0)
        self.input_tokens += added_in
        self.output_tokens += added_out


def build_chat_model(
    *,
    model: str,
    base_url: str,
    api_key: str = "EMPTY",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 60.0,
    disable_thinking: bool = True,
) -> Any:
    """Construct a `ChatOpenAI` client targeting a local vLLM OpenAI-compatible server."""
    from langchain_openai import ChatOpenAI

    extra_body: dict[str, Any] | None = None
    if disable_thinking:
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        extra_body=extra_body,
    )


def build_sqlite_checkpointer(db_path: str | Path) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Create a LangGraph `SqliteSaver` backed by a local SQLite database."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def build_deep_agent_if_available(
    *,
    model: Any,
    tools: Sequence[Any] = (),
    system_prompt: str | None = None,
    subagents: Sequence[Any] | None = None,
    middleware: Sequence[Any] = (),
    checkpointer: Any = None,
    name: str = "langgraph-mcp-harness",
) -> Any:
    """Thin adapter onto upstream `deepagents.create_deep_agent` (verified on v0.7.56)."""
    from deepagents import create_deep_agent

    return create_deep_agent(
        model=model,
        tools=list(tools),
        system_prompt=system_prompt,
        subagents=list(subagents) if subagents is not None else None,
        middleware=list(middleware),
        checkpointer=checkpointer,
        name=name,
    )


def _extract_last_ai_text(messages: Sequence[Any]) -> str:
    """Return text of the final message ONLY if it is a non-empty AIMessage (avoids #8328)."""
    if not messages:
        return ""
    last = messages[-1]
    if not isinstance(last, AIMessage):
        return ""
    text = getattr(last, "text", None)
    if isinstance(text, str):
        return text.strip()
    content = last.content
    if isinstance(content, str):
        return content.strip()
    return ""


def _extract_final_supervisor_text(result: dict[str, Any]) -> str:
    messages = result.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = getattr(msg, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
            if isinstance(msg.content, str) and msg.content.strip():
                return msg.content.strip()
    return ""


class SimulatedProcessCrashError(RuntimeError):
    """Controlled exception simulating a worker crash right after a subagent finishes."""


class _BudgetGuardMiddleware(AgentMiddleware):
    """Enforces shared token SLA inside subagent/supervisor turns with graceful degradation."""

    name = "BudgetGuardMiddleware"

    def __init__(
        self,
        *,
        max_tokens: int,
        telemetry_cb: UsageTelemetryCallback,
        on_degrade: Callable[[], None],
        is_subagent: bool = True,
        min_gen_tokens: int = 128,
        default_max_gen_tokens: int = 768,
    ) -> None:
        self.max_tokens = max_tokens
        self.telemetry_cb = telemetry_cb
        self.on_degrade = on_degrade
        self.is_subagent = is_subagent
        self.min_gen_tokens = min_gen_tokens
        self.default_max_gen_tokens = default_max_gen_tokens

    @staticmethod
    def _estimate_prompt_tokens(messages: Sequence[Any]) -> int:
        # Conservative chars/3.5 estimate plus small tool-schema overhead.
        total_chars = sum(len(str(getattr(m, "content", ""))) for m in messages)
        return int(total_chars / 3.5) + 200

    @staticmethod
    def _summarize_tool_evidence(messages: Sequence[Any]) -> str:
        snippets: list[str] = []
        for msg in messages:
            if getattr(msg, "type", "") == "tool":
                text = str(getattr(msg, "content", "")).strip()
                if text and not text.startswith("["):
                    snippets.append(text[:900])
        if snippets:
            joined = "\n---\n".join(snippets[-2:])
            return (
                "[BUDGET_DEGRADED] Shared token budget limit reached during retrieval. "
                f"Gathered evidence so far:\n{joined}"
            )
        return (
            "[BUDGET_DEGRADED] Shared token budget limit reached before additional retrieval. "
            "Synthesize the best FINAL ANSWER and SUPPORTING FACTS from available context."
        )

    def _maybe_constrain(self, request: ModelRequest) -> tuple[ModelResponse | None, ModelRequest]:
        used_in, used_out = self.telemetry_cb.snapshot()
        used = used_in + used_out
        est_prompt = self._estimate_prompt_tokens(request.messages)
        remaining = self.max_tokens - used

        over_cap = remaining <= self.min_gen_tokens or used + est_prompt >= self.max_tokens
        if self.is_subagent and over_cap:
            self.on_degrade()
            summary = self._summarize_tool_evidence(request.messages)
            return ModelResponse(result=[AIMessage(content=summary)]), request

        headroom = remaining - est_prompt
        if headroom > 0:
            capped = max(self.min_gen_tokens, min(self.default_max_gen_tokens, headroom))
            model = request.model
            if hasattr(model, "bind"):
                return None, request.override(model=model.bind(max_tokens=capped))
        elif not self.is_subagent:
            self.on_degrade()
            model = request.model
            if hasattr(model, "bind"):
                return None, request.override(model=model.bind(max_tokens=self.min_gen_tokens))
        return None, request

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        short, req = self._maybe_constrain(request)
        if short is not None:
            return short
        return handler(req)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        short, req = self._maybe_constrain(request)
        if short is not None:
            return short
        return await handler(req)


class _SupervisorTaskOnlyMiddleware(AgentMiddleware):
    """Expose only the `task` delegation tool to the Supervisor model."""

    name = "SupervisorTaskOnlyMiddleware"

    @staticmethod
    def _filter_tools(request: ModelRequest) -> ModelRequest:
        kept = [
            t
            for t in request.tools
            if (t.get("name") if isinstance(t, dict) else getattr(t, "name", None)) == "task"
        ]
        return request.override(tools=kept)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._filter_tools(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._filter_tools(request))


class DeepAgentMCPRunner:
    """End-to-end `create_deep_agent` + official MCP `ClientSession` + 2x2 ablation runner."""

    def __init__(
        self,
        run_id: str,
        model: Any,
        config: DeepAgentHarnessConfig,
    ) -> None:
        self.run_id = run_id
        self.model = model
        self.config = config
        self._checkpoint_db_path = (
            Path(config.checkpoint_db_path)
            if config.checkpoint_db_path
            else Path(config.db_path).with_suffix(".checkpoints.sqlite3")
        )
        self._checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.context_guard = ContextGuard(config.context_guard)
        self.budget_manager = SharedBudgetManager(
            run_id=run_id,
            budget=config.budget,
            db_path=config.db_path,
        )
        self.executor = ReliableDelegationExecutor(
            db_path=config.db_path,
            budget_manager=self.budget_manager if config.ablation.budget_enabled else None,
            max_retries=config.max_retries,
            base_backoff_s=config.base_backoff_s,
            default_timeout_s=config.subagent_timeout_s,
            enable_recovery=config.ablation.recovery_enabled,
            enable_budget=config.ablation.budget_enabled,
        )

    def close(self) -> None:
        """Close SQLite ledger connections cleanly."""
        self.executor.close()
        self.budget_manager.close()

    async def arun(
        self,
        question: str,
        context: Sequence[tuple[str, Sequence[str]]],
        *,
        fault_plan: FaultPlan | None = None,
        thread_id: str | None = None,
        resume_from_checkpoint: bool = False,
        crash_after_first_delegation: bool = False,
    ) -> DeepAgentRunOutcome:
        """Run or resume one HotpotQA question through `create_deep_agent` and MCP."""
        from deepagents import CompiledSubAgent, FilesystemMiddleware, SubAgentMiddleware
        from deepagents.backends import StateBackend

        started = time.monotonic()
        tid = thread_id or self.run_id
        ablation = self.config.ablation
        telemetry_cb = UsageTelemetryCallback()
        subagent_injector = FaultInjector(fault_plan)
        delegation_records: list[dict[str, Any]] = []
        delegation_calls = 0
        executed_subagent_calls = 0
        delegation_retries = 0
        delegation_recoveries = 0
        budget_denials = 0
        duplicate_exec = False
        clipped_outputs = 0
        executed_subtask_keys: set[str] = set()
        executed_subagent_key_list: list[str] = []
        mcp_stats = MCPCallStats()
        crash_triggered = False

        def _mark_budget_degraded() -> None:
            nonlocal budget_denials
            budget_denials += 1

        async with open_hotpot_mcp_client(context=context, fault_plan=fault_plan) as mcp_client:
            mcp_stats = mcp_client.stats
            mcp_tools = mcp_client.build_langchain_tools(
                run_id=self.run_id,
                enable_budget=ablation.budget_enabled,
                budget_manager=self.budget_manager,
                enable_recovery=ablation.recovery_enabled,
                context_guard=self.context_guard,
                tool_timeout_s=self.config.tool_timeout_s,
                max_retries=self.config.max_retries,
                base_backoff_s=self.config.base_backoff_s,
            )
            researcher_mw: list[AgentMiddleware] = []
            if ablation.budget_enabled:
                researcher_mw.append(
                    _BudgetGuardMiddleware(
                        max_tokens=self.config.budget.max_tokens,
                        telemetry_cb=telemetry_cb,
                        on_degrade=_mark_budget_degraded,
                        is_subagent=True,
                    )
                )
            researcher_graph = create_agent(
                self.model,
                tools=mcp_tools,
                system_prompt=RESEARCHER_SYSTEM_PROMPT,
                middleware=researcher_mw,
                checkpointer=False,
                name="researcher",
            )

            async def _invoke_researcher_once(
                description: str,
                config: RunnableConfig | None,
            ) -> tuple[str, int, int]:
                nonlocal executed_subagent_calls
                executed_subagent_calls += 1
                in_before, out_before = telemetry_cb.snapshot()
                short, fault_val = await subagent_injector.maybe_inject("researcher")
                if short:
                    return str(fault_val), 0, 0
                sub_cfg: RunnableConfig = {
                    "recursion_limit": self.config.subagent_recursion_limit,
                    "callbacks": [telemetry_cb],
                }
                if isinstance(config, dict) and isinstance(config.get("configurable"), dict):
                    clean_cfg = {
                        k: v
                        for k, v in config["configurable"].items()
                        if not str(k).startswith("__pregel")
                    }
                    if clean_cfg:
                        sub_cfg["configurable"] = clean_cfg
                sub_result = await researcher_graph.ainvoke(
                    {"messages": [HumanMessage(content=description)]},
                    config=sub_cfg,
                )
                in_after, out_after = telemetry_cb.snapshot()
                delta_in = max(0, in_after - in_before)
                delta_out = max(0, out_after - out_before)
                text = _extract_last_ai_text(sub_result.get("messages") or [])
                return text, delta_in, delta_out

            async def _researcher_entry(
                sub_state: dict[str, Any],
                config: RunnableConfig | None = None,
            ) -> dict[str, Any]:
                nonlocal delegation_calls, delegation_retries, delegation_recoveries
                nonlocal budget_denials, duplicate_exec, clipped_outputs, crash_triggered

                delegation_calls += 1
                msgs = sub_state.get("messages") or []
                description = str(getattr(msgs[-1], "content", "")) if msgs else question
                desc_hash = hashlib.sha256(description.strip().encode("utf-8")).hexdigest()[:10]
                idem_key = f"{self.run_id}:researcher:{desc_hash}"
                task_id = f"{self.run_id}_d{delegation_calls}"

                # In budget-enabled arms, deny new delegations when parent+subagent tokens
                # leave insufficient headroom (unless this idempotency_key is already cached).
                already_cached = ablation.recovery_enabled and (
                    self.executor._load_succeeded(idem_key) is not None
                )
                if ablation.budget_enabled and not already_cached:
                    cur_in, cur_out = telemetry_cb.snapshot()
                    used_live = cur_in + cur_out
                    rem_live = self.config.budget.max_tokens - used_live
                    if rem_live < self.config.reserve_tokens_per_delegation:
                        budget_denials += 1
                        delegation_records.append(
                            {
                                "task_id": task_id,
                                "idempotency_key": idem_key,
                                "status": TaskStatus.BUDGET_EXHAUSTED.value,
                                "error_type": "token_budget_headroom_exhausted",
                            }
                        )
                        return {
                            "messages": [
                                AIMessage(
                                    content=(
                                        "[BUDGET_EXHAUSTED] Shared token budget reached. "
                                        "Synthesize FINAL ANSWER and SUPPORTING FACTS now."
                                    )
                                )
                            ]
                        }

                if ablation.recovery_enabled:

                    async def _worker(_attempt: int) -> SubtaskOutput:
                        nonlocal duplicate_exec
                        if _attempt == 1:
                            if idem_key in executed_subtask_keys:
                                duplicate_exec = True
                            executed_subagent_key_list.append(idem_key)
                        executed_subtask_keys.add(idem_key)
                        try:
                            text, d_in, d_out = await _invoke_researcher_once(description, config)
                        except BaseException as exc:
                            if is_langgraph_control_flow(exc):
                                raise
                            raise TransientDelegationError(str(exc)) from exc
                        return SubtaskOutput(
                            content=text,
                            input_tokens=d_in,
                            output_tokens=d_out,
                        )

                    res: DelegationResult = await self.executor.execute(
                        task_id=task_id,
                        idempotency_key=idem_key,
                        worker=_worker,
                        reserved_tokens=self.config.reserve_tokens_per_delegation,
                        timeout_seconds=self.config.subagent_timeout_s,
                    )
                    rec = res.model_dump()
                    rec["cache_hit"] = already_cached
                    delegation_records.append(rec)
                    if res.attempts > 1:
                        delegation_retries += res.attempts - 1
                        if res.status == TaskStatus.SUCCEEDED:
                            delegation_recoveries += 1
                    if (
                        crash_after_first_delegation
                        and not crash_triggered
                        and res.status == TaskStatus.SUCCEEDED
                    ):
                        crash_triggered = True
                        raise SimulatedProcessCrashError(
                            "Simulated worker crash after first subagent persisted result."
                        )
                    if res.status == TaskStatus.BUDGET_EXHAUSTED:
                        budget_denials += 1
                        return {
                            "messages": [
                                AIMessage(
                                    content=(
                                        "[BUDGET_EXHAUSTED] Subagent delegation budget reached. "
                                        "Synthesize FINAL ANSWER and SUPPORTING FACTS now."
                                    )
                                )
                            ]
                        }
                    if res.status != TaskStatus.SUCCEEDED:
                        return {
                            "messages": [
                                AIMessage(
                                    content=(
                                        f"[SUBAGENT_{res.status.value.upper()}] "
                                        f"error_type={res.error_type or 'unknown'}"
                                    )
                                )
                            ]
                        }
                    clipped = self.context_guard.clip_tool_output(
                        res.content, tool_name="researcher"
                    )
                    if clipped != res.content:
                        clipped_outputs += 1
                    return {"messages": [AIMessage(content=clipped)]}

                # Non-recovery path: either `base` or `budget_only`.
                reservation = None
                if ablation.budget_enabled:
                    try:
                        reservation = await self.budget_manager.reserve(
                            f"{idem_key}:c{delegation_calls}",
                            tokens=self.config.reserve_tokens_per_delegation,
                            delegations=1,
                        )
                    except BudgetExhaustedError:
                        budget_denials += 1
                        delegation_records.append(
                            {
                                "task_id": task_id,
                                "idempotency_key": idem_key,
                                "status": TaskStatus.BUDGET_EXHAUSTED.value,
                                "error_type": "budget_exhausted",
                            }
                        )
                        return {
                            "messages": [
                                AIMessage(
                                    content=(
                                        "[BUDGET_EXHAUSTED] Shared run budget exhausted. "
                                        "Synthesize FINAL ANSWER and SUPPORTING FACTS now."
                                    )
                                )
                            ]
                        }

                if idem_key in executed_subtask_keys:
                    duplicate_exec = True
                executed_subtask_keys.add(idem_key)
                executed_subagent_key_list.append(idem_key)

                sub_started = time.monotonic()
                try:
                    text, d_in, d_out = await _invoke_researcher_once(description, config)
                except BaseException as exc:
                    if reservation is not None:
                        await self.budget_manager.release(reservation.reservation_id)
                    if is_langgraph_control_flow(exc):
                        raise
                    delegation_records.append(
                        {
                            "task_id": task_id,
                            "idempotency_key": idem_key,
                            "status": TaskStatus.FAILED.value,
                            "attempts": 1,
                            "error_type": type(exc).__name__,
                            "elapsed_ms": round((time.monotonic() - sub_started) * 1000.0, 1),
                            "cache_hit": False,
                        }
                    )
                    raise

                if reservation is not None:
                    await self.budget_manager.settle(
                        reservation.reservation_id,
                        actual_input_tokens=d_in,
                        actual_output_tokens=d_out,
                    )
                delegation_records.append(
                    {
                        "task_id": task_id,
                        "idempotency_key": idem_key,
                        "status": TaskStatus.SUCCEEDED.value if text else TaskStatus.FAILED.value,
                        "attempts": 1,
                        "input_tokens": d_in,
                        "output_tokens": d_out,
                        "elapsed_ms": round((time.monotonic() - sub_started) * 1000.0, 1),
                        "error_type": None if text else "empty_response",
                        "cache_hit": False,
                    }
                )
                if crash_after_first_delegation and not crash_triggered:
                    crash_triggered = True
                    raise SimulatedProcessCrashError(
                        "Simulated worker crash after first subagent returned."
                    )
                return {"messages": [AIMessage(content=text)]}

            compiled_researcher = CompiledSubAgent(
                name="researcher",
                description=(
                    "Retrieves and reads HotpotQA corpus passages via MCP tools "
                    "(`search_passages`, `read_passage`) and returns cited evidence."
                ),
                runnable=RunnableLambda(func=lambda s: s, afunc=_researcher_entry),
            )

            error_type: str | None = None
            error_message: str | None = None
            final_text = ""

            backend = StateBackend()
            sup_middleware: list[AgentMiddleware] = [
                FilesystemMiddleware(backend=backend, tools=["read_file"]),
                SubAgentMiddleware(backend=backend, subagents=[compiled_researcher]),
                _SupervisorTaskOnlyMiddleware(),
            ]
            if ablation.budget_enabled:
                sup_middleware.append(
                    _BudgetGuardMiddleware(
                        max_tokens=self.config.budget.max_tokens,
                        telemetry_cb=telemetry_cb,
                        on_degrade=_mark_budget_degraded,
                        is_subagent=False,
                    )
                )

            async with AsyncSqliteSaver.from_conn_string(
                str(self._checkpoint_db_path)
            ) as async_saver:
                agent = build_deep_agent_if_available(
                    model=self.model,
                    tools=[],
                    system_prompt=SUPERVISOR_SYSTEM_PROMPT,
                    subagents=[compiled_researcher],
                    middleware=sup_middleware,
                    checkpointer=async_saver,
                    name="hotpot-supervisor",
                )
                hard_timeout = (
                    self.config.budget.deadline_seconds
                    if ablation.budget_enabled
                    else self.config.base_hard_timeout_s
                )
                graph_input: Any = (
                    None
                    if resume_from_checkpoint
                    else {"messages": [HumanMessage(content=question)]}
                )
                try:
                    raw_res = await asyncio.wait_for(
                        agent.ainvoke(
                            graph_input,
                            config={
                                "configurable": {"thread_id": tid},
                                "recursion_limit": self.config.recursion_limit,
                                "callbacks": [telemetry_cb],
                            },
                        ),
                        timeout=hard_timeout,
                    )
                    final_text = _extract_final_supervisor_text(raw_res)
                except SimulatedProcessCrashError as exc:
                    error_type = type(exc).__name__
                    error_message = str(exc)
                except BaseException as exc:
                    if is_langgraph_control_flow(exc):
                        raise
                    error_type = type(exc).__name__
                    error_message = str(exc)[:500]

        elapsed_s = time.monotonic() - started
        total_tokens = telemetry_cb.input_tokens + telemetry_cb.output_tokens
        budget_overrun = total_tokens > self.config.budget.max_tokens
        recovered = (mcp_stats.tool_recoveries + delegation_recoveries) > 0

        return DeepAgentRunOutcome(
            run_id=self.run_id,
            ablation=ablation,
            final_text=final_text,
            input_tokens=telemetry_cb.input_tokens,
            output_tokens=telemetry_cb.output_tokens,
            total_tokens=total_tokens,
            llm_calls=telemetry_cb.llm_calls,
            delegation_calls=delegation_calls,
            executed_subagent_calls=executed_subagent_calls,
            executed_subagent_keys=executed_subagent_key_list,
            delegated=delegation_calls > 0,
            mcp_tool_calls=mcp_stats.tool_calls,
            mcp_tool_errors=mcp_stats.tool_errors,
            mcp_tool_retries=mcp_stats.tool_retries,
            mcp_tool_recoveries=mcp_stats.tool_recoveries,
            delegation_retries=delegation_retries,
            delegation_recoveries=delegation_recoveries,
            recovered=recovered,
            budget_denials=budget_denials,
            budget_degraded=budget_denials > 0,
            budget_overrun=budget_overrun,
            duplicate_exec=duplicate_exec,
            clipped_outputs=clipped_outputs,
            elapsed_s=round(elapsed_s, 3),
            error_type=error_type,
            error_message=error_message,
            delegation_results=delegation_records,
            mcp_events=mcp_stats.events,
        )


class HarnessGraphRunner:
    """Compiles a checkpointed LangGraph workflow governed by the 2x2 ablation switches."""

    def __init__(
        self,
        run_id: str,
        config: HarnessGraphConfig,
        *,
        subagent_worker: Callable[[str, int], Awaitable[SubtaskOutput | str | dict[str, Any]]],
        synthesizer: Callable[[str, list[dict[str, Any]]], str] | None = None,
        context_guard_config: ContextGuardConfig | None = None,
    ) -> None:
        self.run_id = run_id
        self.config = config
        self.subagent_worker = subagent_worker
        self.synthesizer = synthesizer or self._default_synthesizer
        self.context_guard = ContextGuard(context_guard_config)

        self.budget_manager = SharedBudgetManager(
            run_id=run_id,
            budget=config.budget,
            db_path=config.db_path,
        )
        self.executor = ReliableDelegationExecutor(
            db_path=config.db_path,
            budget_manager=self.budget_manager if config.ablation.budget_enabled else None,
            max_retries=config.max_retries,
            default_timeout_s=config.default_timeout_s,
            enable_recovery=config.ablation.recovery_enabled,
            enable_budget=config.ablation.budget_enabled,
        )
        self._checkpoint_db_path = (
            Path(config.checkpoint_db_path)
            if config.checkpoint_db_path
            else Path(config.db_path).with_suffix(".checkpoints.sqlite3")
        )
        self._builder = self._build_graph()
        self.checkpointer, self._ckpt_conn = build_sqlite_checkpointer(self._checkpoint_db_path)
        self.graph = self._builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _default_synthesizer(question: str, delegations: list[dict[str, Any]]) -> str:
        contents = [d["content"] for d in delegations if d.get("content")]
        return " ".join(contents).strip() if contents else f"Unable to answer: {question}"

    def _build_graph(self) -> StateGraph:
        builder: StateGraph = StateGraph(HarnessState)

        async def delegate_node(state: HarnessState) -> dict[str, Any]:
            question = state["question"]
            idem_key = f"{self.run_id}:subtask:0"
            result: DelegationResult = await self.executor.execute(
                task_id=f"{self.run_id}_t0",
                idempotency_key=idem_key,
                worker=lambda attempt: self.subagent_worker(question, attempt),
            )
            messages = list(state.get("messages", []))
            messages.append(
                {
                    "role": "tool",
                    "name": "subagent_delegate",
                    "content": result.content or f"[{result.status.value}]",
                }
            )
            guarded = self.context_guard.guard_messages(messages)
            return {
                "messages": guarded,
                "delegations": [result.model_dump()],
            }

        def synthesize_node(state: HarnessState) -> dict[str, Any]:
            answer = self.synthesizer(state["question"], state.get("delegations", []))
            return {"final_answer": answer}

        builder.add_node("delegate", delegate_node)
        builder.add_node("synthesize", synthesize_node)
        builder.add_edge(START, "delegate")
        builder.add_edge("delegate", "synthesize")
        builder.add_edge("synthesize", END)
        return builder

    async def arun(self, question: str, *, thread_id: str | None = None) -> HarnessState:
        """Execute or resume a checkpointed async run using `AsyncSqliteSaver`."""
        tid = thread_id or self.run_id
        async with AsyncSqliteSaver.from_conn_string(
            str(self._checkpoint_db_path)
        ) as async_saver:
            compiled = self._builder.compile(checkpointer=async_saver)
            return await compiled.ainvoke(
                {"question": question, "messages": [{"role": "user", "content": question}]},
                config={"configurable": {"thread_id": tid}},
            )

    def close(self) -> None:
        """Release all SQLite connections."""
        self.executor.close()
        self.budget_manager.close()
        self._ckpt_conn.close()
