# Upstream Source Map: `langchain-ai/deepagents` (v0.7.56)

Design notes from a read-only inspection of [`langchain-ai/deepagents`](https://github.com/langchain-ai/deepagents) at commit `585440d` (`deepagents==0.7.56`). Line numbers below refer to that commit inside the monorepo subdirectory `libs/deepagents`.

- **Python & core dependencies**: Python `>=3.11,<4.0`; `langgraph>=1.3.6,<2.0.0`; `langchain>=1.7.1,<2.0.0`; `langchain-core>=1.9.6,<2.0.0`.
- **Why this matters for `langgraph-mcp-harness`**: our runtime guards wrap upstream subagent delegation rather than forking `deepagents`. Understanding where upstream handles retries, state merging, and terminal messages explains which failure modes remain our responsibility.

## Upstream Open Issues Relevant to Reliability

Verified against `gh issue view` on 2026-12-24 (both still open at that time):

1. **[#8328](https://github.com/langchain-ai/deepagents/issues/8328)** — *task returns a subagent's intermediate preamble as its answer when the final completion is empty*.
   - Root cause: `_return_command_with_state_update` (`middleware/subagents.py`, L875–885) walks backward through message history when the final `AIMessage` is empty, picking up an earlier intermediate preamble before tool calls and returning it as the subagent's answer.
   - Consequence for our harness: this motivates explicit empty-terminal detection and bounded retry in `ReliableDelegationExecutor` rather than trusting the raw `task` string.
2. **[#7835](https://github.com/langchain-ai/deepagents/issues/7835)** — *Parallel subagents edit separate release docs, but only one edit survives*.
   - Root cause: `_return_command_with_state_update` (`middleware/subagents.py`, L855–862) filters state via `_is_unchanged` and writes back a full state snapshot; concurrent subagents writing overlapping filesystem state collide on merge.

## Key Source Files

### 1. `libs/deepagents/deepagents/graph.py` (1,154 lines)

- `DeepAgentState` (L77–80): default graph state schema.
- `create_deep_agent(...)` (L330–1153): main factory. Signature (abbreviated):

  ```python
  def create_deep_agent(
      model: str | BaseChatModel | None = None,
      tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
      *,
      system_prompt: str | SystemMessage | None = None,
      middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (),
      subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None = None,
      backend: BackendProtocol | None = None,
      interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
      state_schema: type[DeepAgentState] | None = None,
      checkpointer: Checkpointer | None = None,
      store: BaseStore | None = None,
      ...
  ) -> CompiledStateGraph[...]
  ```

- Middleware assembly order (L1025–1153):
  1. `FilesystemMiddleware` (L1026), then `SubAgentMiddleware` (L1034, if inline subagents exist).
  2. `_ParentNotifierMiddleware`, summarization middleware, `PatchToolCallsMiddleware` (L1046–1052).
  3. Optional async subagent middleware, profile extensions, skills, tool search, prompt caching, and memory middleware (L1054–1079).
  4. HITL, unsupported-content, and model-refusal guards (L1091–1094).
  5. Caller-supplied middleware via `_apply_custom_middleware` (L1101); `private_state_keys` propagated back into `SubAgentMiddleware` (L1116–1118); compiled via `create_agent(...)` with `recursion_limit=9_999` (L1131–1153).
- Upstream PR gates (`libs/DEVELOPMENT.md`, `.github/PULL_REQUEST_TEMPLATE.md`): external PRs must reference a maintainer-approved, assigned issue/discussion; Conventional Commits titles; single-package scope; no unapproved `uv.lock` or dependency edits; `uv` + `make lint` (`ruff` + `ty`) + `make test` with strict warning filtering.

### 2. `libs/deepagents/deepagents/middleware/subagents.py` (1,192 lines)

- `create_sub_agent(spec: SubAgent, *, state_schema=None, response_format=None)` (L627–682): compiles a declarative `SubAgent` spec into a runnable graph.
- `_run_subagent` (L717–728) / `_arun_subagent` (L731–742): streams `Pregel` graphs (`stream_mode=["values", "checkpoints"]`) to track `checkpoint_ns`, falling back to `invoke`/`ainvoke` for non-graph runnables (such as `CompiledSubAgent` wrapping a plain `Runnable`).
- `_build_task_tool(subagents, task_description=None, *, private_state_keys=frozenset(), state_schema=None)` (L745–1042):
  - `_return_command_with_state_update(result, tool_call_id, inputs, *, checkpoint_ns)` (L845–895): drops private/unchanged state keys, extracts `structured_response` or refusal, otherwise walks backward to the last non-empty `AIMessage` (see `#8328`), and returns a `Command(update={..., "messages": [ToolMessage(...)]})`.
  - `_validate_and_prepare_state(...)` (L912–945): strips `_EXCLUDED_STATE_KEYS | private_state_keys` from forwarded state; passes a single `HumanMessage` for standard subagents.
  - `task(...)` (L947–986) / `atask(...)` (L988–1027): validates `subagent_type` and `tool_call_id` and tags tracing metadata (`ls_agent_type="subagent"`). Only `ModelRefusalError` and `StructuredOutputValidationError` are caught locally; other exceptions—including LangGraph control-flow signals—propagate upward.

### 3. `libs/deepagents/deepagents/middleware/patch_tool_calls.py` (53 lines)

- `PatchToolCallsMiddleware.before_agent(state, runtime)` (L17–52): scans for dangling `tool_calls` / `invalid_tool_calls` without matching `ToolMessage`s and rebuilds the message list with placeholder `ToolMessage(status="error")` entries.

### 4. `libs/deepagents/deepagents/middleware/_overflow_clip.py` (207 lines)

- `_derive_overflow_clip_threshold_tokens` (L36–50): derives clipping threshold from the retained token budget (default ~5,000 tokens).
- `_clip_overflow_tail` (L131–173) / `_aclip_overflow_tail` (L176–206): on `ContextOverflowError` fallback summarization, clips trailing `ToolMessage` payloads (`read_file` head-clipped at 4,000 chars; other tool payloads offloaded to `/large_tool_results/{tool_call_id}`).

### 5. `libs/deepagents/tests/unit_tests/test_subagents.py` (3,803 lines)

- Mock style: `_ScriptedChatModel(BaseChatModel)` (L57–92) yields scripted `AIMessage` objects in order and repeats the last one when exhausted (avoiding `StopIteration`); used with `GenericFakeChatModel` and `InMemorySaver` to test checkpoint namespaces and state isolation.

## How This Harness Composes Upstream

`DeepAgentMCPRunner` in `src/harness_runtime/graph_runner.py` builds on `create_deep_agent` without modifying upstream code:

1. **Supervisor**: `create_deep_agent` with `FilesystemMiddleware(backend=StateBackend(), tools=["read_file"])` (satisfies upstream's filesystem middleware constraints without exposing write tools) and `SubAgentMiddleware(backend=StateBackend(), subagents=[researcher_compiled])`, where `researcher` is a pre-compiled `CompiledSubAgent` (`checkpointer=False`) that calls the MCP retrieval server. `_SupervisorTaskOnlyMiddleware` restricts the Supervisor's visible tools to `task` so multi-hop retrieval genuinely flows through subagent delegation.
2. **Checkpointing & ledger isolation**: LangGraph `AsyncSqliteSaver` writes to `<run>.checkpoints.sqlite3`, while `SharedBudgetManager` and `ReliableDelegationExecutor` use a separate WAL-mode SQLite database `<run>.sqlite3`.
3. **Outer guard layer**: `_BudgetGuardMiddleware` (budget reservation and controlled degradation) and `ReliableDelegationExecutor` (timeout cancellation, bounded exponential-backoff retries, `empty_response` classification, and SQLite idempotency caching) sit around subagent execution while explicitly re-raising `asyncio.CancelledError` and LangGraph control-flow exceptions (`GraphInterrupt`, `NodeInterrupt`, `ParentCommand`, `GraphBubbleUp`).
