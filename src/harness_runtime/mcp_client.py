"""Official MCP Python SDK client bridge exposing HotpotQA retrieval tools to LangChain."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import anyio
from langchain_core.tools import BaseTool, StructuredTool
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
from pydantic import BaseModel, Field

from harness_runtime.budget import BudgetExhaustedError, SharedBudgetManager
from harness_runtime.context_guard import ContextGuard
from harness_runtime.mcp_server import HotpotMCPService, create_hotpot_mcp_server
from harness_runtime.schemas import FaultPlan


class SearchPassagesArgs(BaseModel):
    """Schema for the MCP `search_passages` tool."""

    query: str = Field(description="Search query keywords for HotpotQA context paragraphs.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of top paragraphs to return.")


class ReadPassageArgs(BaseModel):
    """Schema for the MCP `read_passage` tool."""

    title: str = Field(description="Exact title of the paragraph to read.")


@dataclass
class MCPCallStats:
    """Mutable telemetry counters collected across one MCP session."""

    tool_calls: int = 0
    tool_errors: int = 0
    tool_retries: int = 0
    tool_recoveries: int = 0
    tool_timeouts: int = 0
    empty_tool_responses: int = 0
    budget_denials: int = 0
    clipped_outputs: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)


def _extract_mcp_result_text(result: Any) -> str:
    """Serialize an MCP `CallToolResult` to plain text/JSON for LLM consumption."""
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and list(structured.keys()) == ["result"]:
            inner = structured["result"]
            if isinstance(inner, str):
                return inner
            return json.dumps(inner, ensure_ascii=False)
        return json.dumps(structured, ensure_ascii=False)

    blocks = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(str(block))
    return "\n".join(parts)


class MCPHotpotClient:
    """Active official MCP `ClientSession` bound to a read-only `HotpotMCPService`."""

    def __init__(
        self,
        session: ClientSession,
        service: HotpotMCPService,
        *,
        stats: MCPCallStats | None = None,
    ) -> None:
        self.session = session
        self.service = service
        self.stats = stats if stats is not None else MCPCallStats()

    async def list_tool_names(self) -> list[str]:
        """Query tool names over the live MCP protocol session."""
        resp = await self.session.list_tools()
        return [tool.name for tool in resp.tools]

    async def call_tool_raw(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        """Invoke an MCP tool over `ClientSession` and return `(is_error, payload_text)`."""
        result = await self.session.call_tool(name, arguments)
        is_err = bool(getattr(result, "is_error", getattr(result, "isError", False)))
        return is_err, _extract_mcp_result_text(result)

    def build_langchain_tools(
        self,
        *,
        run_id: str,
        enable_budget: bool = False,
        budget_manager: SharedBudgetManager | None = None,
        enable_recovery: bool = False,
        context_guard: ContextGuard | None = None,
        tool_timeout_s: float = 10.0,
        max_retries: int = 2,
        base_backoff_s: float = 0.05,
    ) -> list[BaseTool]:
        """Wrap MCP `search_passages` and `read_passage` as async LangChain tools."""
        call_seq = 0

        async def _invoke_guarded(tool_name: str, arguments: dict[str, Any]) -> str:
            nonlocal call_seq
            call_seq += 1
            local_seq = call_seq
            started = time.monotonic()

            reservation = None
            if enable_budget and budget_manager is not None:
                idem_key = f"{run_id}:mcp:{tool_name}:{local_seq}"
                try:
                    reservation = await budget_manager.reserve(
                        idem_key,
                        tokens=0,
                        tool_calls=1,
                        delegations=0,
                    )
                except BudgetExhaustedError as exc:
                    self.stats.budget_denials += 1
                    self.stats.events.append(
                        {"tool": tool_name, "seq": local_seq, "outcome": "budget_exhausted"}
                    )
                    return f"[BUDGET_EXHAUSTED] {exc}"

            max_attempts = 1 + (max_retries if enable_recovery else 0)
            last_error = ""

            for attempt in range(1, max_attempts + 1):
                self.stats.tool_calls += 1
                try:
                    if enable_recovery:
                        effective_timeout = tool_timeout_s
                        if enable_budget and budget_manager is not None:
                            effective_timeout = min(
                                effective_timeout,
                                max(0.05, budget_manager.remaining().deadline_remaining_s),
                            )
                        is_error, payload = await asyncio.wait_for(
                            self.call_tool_raw(tool_name, arguments),
                            timeout=effective_timeout,
                        )
                    else:
                        is_error, payload = await self.call_tool_raw(tool_name, arguments)
                except TimeoutError:
                    self.stats.tool_timeouts += 1
                    last_error = f"MCP tool '{tool_name}' timed out after {tool_timeout_s:.2f}s"
                    if enable_recovery and attempt < max_attempts:
                        self.stats.tool_retries += 1
                        await asyncio.sleep(base_backoff_s * (2 ** (attempt - 1)))
                        continue
                    if reservation is not None and budget_manager is not None:
                        await budget_manager.release(reservation.reservation_id)
                    self.stats.events.append(
                        {
                            "tool": tool_name,
                            "seq": local_seq,
                            "attempt": attempt,
                            "outcome": "timeout",
                            "elapsed_ms": round((time.monotonic() - started) * 1000.0, 1),
                        }
                    )
                    return f"[TOOL_TIMEOUT] {last_error}"

                if is_error:
                    self.stats.tool_errors += 1
                    last_error = payload or f"MCP tool '{tool_name}' returned error"
                    if enable_recovery and attempt < max_attempts:
                        self.stats.tool_retries += 1
                        await asyncio.sleep(base_backoff_s * (2 ** (attempt - 1)))
                        continue
                    if reservation is not None and budget_manager is not None:
                        await budget_manager.settle(
                            reservation.reservation_id,
                            actual_input_tokens=0,
                            actual_output_tokens=0,
                            tool_calls=1,
                        )
                    self.stats.events.append(
                        {
                            "tool": tool_name,
                            "seq": local_seq,
                            "attempt": attempt,
                            "outcome": "error",
                            "error": last_error[:200],
                        }
                    )
                    return f"[MCP_TOOL_ERROR] {last_error}"

                if not payload or not payload.strip():
                    self.stats.empty_tool_responses += 1
                    if enable_recovery and attempt < max_attempts:
                        self.stats.tool_retries += 1
                        await asyncio.sleep(base_backoff_s * (2 ** (attempt - 1)))
                        continue
                    if reservation is not None and budget_manager is not None:
                        await budget_manager.settle(
                            reservation.reservation_id,
                            actual_input_tokens=0,
                            actual_output_tokens=0,
                            tool_calls=1,
                        )
                    self.stats.events.append(
                        {
                            "tool": tool_name,
                            "seq": local_seq,
                            "attempt": attempt,
                            "outcome": "empty_response",
                        }
                    )
                    return "[EMPTY_TOOL_RESPONSE]"

                if attempt > 1:
                    self.stats.tool_recoveries += 1

                if enable_recovery and context_guard is not None:
                    clipped = context_guard.clip_tool_output(payload, tool_name=tool_name)
                    if clipped != payload:
                        self.stats.clipped_outputs += 1
                    payload = clipped

                if reservation is not None and budget_manager is not None:
                    await budget_manager.settle(
                        reservation.reservation_id,
                        actual_input_tokens=0,
                        actual_output_tokens=0,
                        tool_calls=1,
                    )
                self.stats.events.append(
                    {
                        "tool": tool_name,
                        "seq": local_seq,
                        "attempt": attempt,
                        "outcome": "ok",
                        "recovered": attempt > 1,
                        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 1),
                    }
                )
                return payload

            return f"[MCP_TOOL_ERROR] {last_error}"

        async def _search_passages(query: str, top_k: int = 3) -> str:
            return await _invoke_guarded("search_passages", {"query": query, "top_k": top_k})

        async def _read_passage(title: str) -> str:
            return await _invoke_guarded("read_passage", {"title": title})

        return [
            StructuredTool.from_function(
                coroutine=_search_passages,
                name="search_passages",
                description=(
                    "Search candidate HotpotQA paragraphs by lexical/BM25 relevance. "
                    "Returns JSON list of {title, score, snippet}."
                ),
                args_schema=SearchPassagesArgs,
            ),
            StructuredTool.from_function(
                coroutine=_read_passage,
                name="read_passage",
                description=(
                    "Read a full HotpotQA paragraph by exact title. "
                    "Returns numbered sentences [0], [1], ... for exact citation."
                ),
                args_schema=ReadPassageArgs,
            ),
        ]


@asynccontextmanager
async def open_hotpot_mcp_client(
    context: Sequence[tuple[str, Sequence[str]]],
    *,
    fault_plan: FaultPlan | None = None,
    server_name: str = "hotpot-readonly-retriever",
) -> AsyncIterator[MCPHotpotClient]:
    """Open a real in-process MCP JSON-RPC ClientSession over memory streams."""
    service = create_hotpot_mcp_server(
        context=context,
        fault_plan=fault_plan,
        server_name=server_name,
    )
    lowlevel = service.mcp._lowlevel_server
    init_options = lowlevel.create_initialization_options()

    async with AsyncExitStack() as stack:
        client_streams, server_streams = await stack.enter_async_context(
            create_client_server_memory_streams()
        )
        tg = await stack.enter_async_context(anyio.create_task_group())
        tg.start_soon(lowlevel.run, server_streams[0], server_streams[1], init_options)
        session = await stack.enter_async_context(
            ClientSession(client_streams[0], client_streams[1])
        )
        await session.initialize()
        try:
            yield MCPHotpotClient(session=session, service=service)
        finally:
            tg.cancel_scope.cancel()
