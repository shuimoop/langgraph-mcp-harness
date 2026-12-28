# langgraph-mcp-harness

[![CI](https://github.com/shuimoop/langgraph-mcp-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/shuimoop/langgraph-mcp-harness/actions/workflows/ci.yml)

A reliability-first multi-agent runtime harness for **`LangGraph` + `deepagents` + official `MCP` 2.x Python SDK**, designed to make delegated tool-using agents predictable under real tool faults, tight token SLAs, and mid-run process crashes.

Evaluated end-to-end on the frozen HotpotQA Distractor held-out split (`test_120`, 120 questions) with local `Qwen3-8B` across **1,020 real executions** (**960** 2×2 ablation runs + **60** two-stage crash-resume runs).

---

## Architecture

The Supervisor (`create_deep_agent`) holds **no direct retrieval tools**—it must delegate multi-hop retrieval through `deepagents`'s `task` tool to a compiled `researcher` subagent backed by a real `MCP` 2.x `ClientSession`. State checkpoints and runtime accounting are strictly isolated across two SQLite databases to prevent write-lock contention.

```text
+----------------------------------------------------------------------------------+
|  Supervisor Agent  (deepagents create_deep_agent + LangGraph AsyncSqliteSaver)   |
|  - Tools filtered to `task` only (_SupervisorTaskOnlyMiddleware)                 |
|  - Checkpoints persisted in `<run>.checkpoints.sqlite3` (DB #1)                  |
+---------------------------------------+------------------------------------------+
                                        | task(subagent_type="researcher", ...)
                                        v
+----------------------------------------------------------------------------------+
|  Runtime Guard Layer (isolated WAL ledger `<run>.sqlite3`, DB #2)                |
|                                                                                  |
|  1. SharedBudgetManager        asyncio.Lock + SQLite WAL atomic reserve/settle   |
|     & _BudgetGuardMiddleware   token SLA enforcement + controlled degradation    |
|  2. ReliableDelegationExecutor bounded retry w/ backoff, asyncio.wait_for cancel |
|                                empty-response isolation, SQLite idempotency      |
|                                strict passthrough of GraphInterrupt/CancelledErr |
|  3. ContextGuard               deterministic head-tail clipping, duplicate obs   |
|                                folding, system/[ANCHOR] message pinning          |
+---------------------------------------+------------------------------------------+
                                        | CompiledSubAgent (checkpointer=False)
                                        v
+----------------------------------------------------------------------------------+
|  Researcher Subagent  -->  MCPHotpotClient (mcp.ClientSession over memory stream)|
|                            --> HotpotMCPService (official MCP 2.x SDK)           |
|                                - search_passages(query, top_k)  [BM25, no gold]  |
|                                - read_passage(title)            [numbered sents] |
|                                - FaultInjector (deterministic seed-based faults) |
+----------------------------------------------------------------------------------+
```

---

## Core System Invariants

Every runtime invariant is enforced in code and verified offline (0 GPU) by `pytest`:

| # | Runtime Invariant | Enforcement Mechanism | Offline Test Verification |
|---|---|---|---|
| 1 | **Atomic Concurrent Budget Reservation** | `SharedBudgetManager` (`asyncio.Lock` + SQLite `BEGIN IMMEDIATE`) ensures only 1 coroutine wins the final tokens; cancelled/failed calls release reservations. | `tests/test_budget_concurrency.py` |
| 2 | **Dual-SQLite Write-Lock Isolation** | Runtime budget/idempotency tables run in WAL mode on `<run>.sqlite3`, physically separated from LangGraph `AsyncSqliteSaver` (`<run>.checkpoints.sqlite3`). | `tests/test_splits_and_deepagent_runner.py`, `tests/test_phase2b_components.py` |
| 3 | **Restart Idempotency & Zero Double-Charging** | `delegation_results` + `budget_ledger` `UNIQUE(run_id, idempotency_key)` skip completed Stage-1 keys on resume while allowing legitimate new multi-hop keys. | `tests/test_budget_concurrency.py`, `tests/test_delegation_recovery.py`, `tests/test_phase2b_components.py` |
| 4 | **Empty-Response & Timeout Failure Isolation** | `ReliableDelegationExecutor` retries transient errors/blank completions with backoff, cancels slow calls via `asyncio.wait_for`, and tags empty terminals `empty_response`. | `tests/test_delegation_recovery.py` |
| 5 | **LangGraph Control-Flow Passthrough** | `GraphInterrupt`, `NodeInterrupt`, `ParentCommand`, `GraphBubbleUp`, and `asyncio.CancelledError` are never swallowed by `except Exception` and release reserved budget before propagating. | `tests/test_delegation_recovery.py` |
| 6 | **Real MCP 2.x Protocol & Zero Label Leakage** | `HotpotPassageStore` indexes only `context` passages (strictly excluding `answer` and `supporting_facts`); `MCPHotpotClient` speaks real `mcp.ClientSession` tool calls. | `tests/test_mcp_and_eval.py`, `tests/test_splits_and_deepagent_runner.py` |

---

## Empirical Results (`Qwen3-8B` × HotpotQA `test_120`, 1,020 Real Runs)

All numbers below are sourced directly from our frozen held-out evaluation (`test_120`: 80 `bridge` + 40 `comparison` questions from HotpotQA Distractor, `seed=42`, strictly disjoint from `dev_20`; **zero hyperparameter or prompt tuning on `test_120`**).

**Data provenance & auditability**: Aggregate metrics live in [`results/phase2b_summary.json`](results/phase2b_summary.json) (write-up: [`results/README.md`](results/README.md)). All **1,020 raw per-run JSONL trajectories** are published in the [`v0.1.0` release](https://github.com/shuimoop/langgraph-mcp-harness/releases/tag/v0.1.0) and reproduce the aggregate summary **exactly** when re-analyzed with `scripts/analyze_phase2b.py` (`--resamples 4000 --seed 0`).

- **Serving setup**: Local `Qwen3-8B` via `vLLM 0.28.0` (`--tool-call-parser hermes`, `--max-model-len 16384`, `enable_thinking=False`, `temperature=0.0`).
- **Unified SLA**: `--budget-tokens 5000`, `max_tool_calls=12`, `max_delegations=4`, `tool_timeout=2.5s`, `subagent_timeout=35.0s`, `concurrency=6`.
- **Deterministic Fault Plan (`fault` arms)**: identical per-question seed across all 4 modes—1st `search_passages` returns HTTP 503, `idx % 3 == 0` injects 1st `researcher` empty response, `idx % 4 == 1` injects 3.5s `read_passage` timeout.

### Table 1: Main 2×2 Ablation on Frozen `test_120` (8 Arms × 120 = 960 Runs)

| Arm | Ans EM | Ans F1 | SP F1 | Joint F1 | Del Rate | Rec Rate | Overrun (>5k) | Degraded | Avg / Med / P95 Tokens | Tokens / Correct (EM=1) | Avg MCP | P95 Lat | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `base_clean` | 0.4583 | 0.5522 | 0.3253 | 0.2454 | 1.000 | 0.000 | 0.1583 | 0.0000 | 4,151 / 3,992 / 6,939 | 9,056.5 | 2.20 | 12.22s | 0 |
| `budget_only_clean` | 0.4500 | 0.5509 | 0.3058 | 0.2406 | 1.000 | 0.000 | 0.1417 | 0.1417 | 3,985 / 4,007 / 5,599 | 8,854.5 | 2.11 | 10.00s | 0 |
| `recovery_only_clean` | 0.4583 | 0.5543 | 0.3286 | 0.2433 | 1.000 | 0.000 | 0.1833 | 0.0000 | 4,310 / 3,990 / 7,862 | 9,403.6 | 2.29 | 12.08s | 0 |
| `full_clean` | 0.4333 | 0.5278 | 0.3183 | 0.2396 | 1.000 | 0.000 | 0.1250 | 0.1417 | 3,967 / 4,023 / 5,483 | 9,154.6 | 2.09 | 10.05s | 0 |
| **`base_fault`** | 0.3667 | 0.4737 | 0.3433 | 0.2359 | 1.000 | 0.000 | **0.3917** | 0.0000 | 5,070 / 4,568 / 8,966 | **13,827.6** | 3.04 | 15.52s | 1† |
| `budget_only_fault` | 0.3750 | 0.4814 | 0.3142 | 0.2073 | 1.000 | 0.000 | 0.3917 | 0.2333 | 4,655 / 4,571 / 6,565 | 12,413.9 | 2.82 | 13.12s | 0 |
| `recovery_only_fault` | **0.4500** | **0.5553** | 0.3186 | 0.2405 | 1.000 | 1.000 | 0.2000 | 0.0000 | 4,302 / 4,007 / 7,821 | 9,558.9 | 3.44 | 13.70s | 0 |
| **`full_fault`** | 0.4417 | **0.5461** | 0.3050 | 0.2403 | 1.000 | **1.000** | **0.1500** | 0.1667 | **4,008 / 4,007 / 5,805** | **9,074.2** | 3.26 | **10.98s** | 0 |

† `base_fault` hit 1 `GraphRecursionError` (`idx=48`, 7,872 tokens); `budget_only`, `recovery_only`, and `full` had 0 crashes. Under faults, `full_fault` cuts **Tokens per Correct Answer** by **34.4%** (`13,827.6 → 9,074.2`) and **P95 latency** by **29.3%** (`15.52s → 10.98s`).

### Table 2: Paired Bootstrap 95% Confidence Intervals (4,000 Replicates, `seed=0`, Clustered by `qid`)

`*` denotes a 95% CI strictly excluding 0. Intervals crossing 0 are reported transparently as statistically non-significant.

| Contrast (Treatment − Baseline) | Δ Answer EM [95% CI] | Δ Answer F1 [95% CI] | Δ Joint F1 [95% CI] | Δ Total Tokens [95% CI] | Δ Budget Overrun [95% CI] |
|---|---|---|---|---|---|
| `clean`: `budget_only − base` | -0.0083 [-0.0417, +0.0250] | -0.0012 [-0.0378, +0.0344] | -0.0048 [-0.0289, +0.0184] | **-166.4 [-315.9, -29.6]\*** | -0.0167 [-0.0667, +0.0333] |
| `clean`: `recovery_only − base` | 0.0000 [0.0000, 0.0000] | +0.0021 [-0.0026, +0.0089] | -0.0021 [-0.0160, +0.0118] | **+159.1 [+19.8, +318.4]\*** | +0.0250 [0.0000, +0.0583] |
| `clean`: `full − base` | -0.0250 [-0.0667, +0.0083] | -0.0244 [-0.0628, +0.0101] | -0.0058 [-0.0348, +0.0265] | **-183.9 [-317.6, -64.1]\*** | -0.0333 [-0.0750, 0.0000] |
| `fault`: `budget_only − base` | +0.0083 [-0.0500, +0.0583] | +0.0076 [-0.0511, +0.0632] | -0.0286 [-0.0669, +0.0069] | **-414.9 [-633.0, -214.0]\*** | 0.0000 [-0.0417, +0.0417] |
| `fault`: `recovery_only − base` | **+0.0833 [+0.0167, +0.1500]\*** | **+0.0816 [+0.0151, +0.1512]\*** | +0.0046 [-0.0475, +0.0586] | **-768.7 [-1110.9, -424.9]\*** | **-0.1917 [-0.2917, -0.1000]\*** |
| **`fault`: `full − base`** | **+0.0750 [+0.0083, +0.1500]\*** | **+0.0724 [+0.0070, +0.1398]\*** | +0.0044 [-0.0448, +0.0529] | **-1062.4 [-1369.7, -769.9]\*** | **-0.2417 [-0.3333, -0.1583]\*** |
| `fault`: `full − recovery_only` | -0.0083 [-0.0417, +0.0250] | -0.0092 [-0.0472, +0.0267] | -0.0002 [-0.0268, +0.0281] | **-293.7 [-490.5, -126.0]\*** | -0.0500 [-0.1000, 0.0000] |
| `fault`: `full − budget_only` | **+0.0667 [+0.0083, +0.1333]\*** | **+0.0647 [+0.0105, +0.1238]\*** | +0.0330 [-0.0168, +0.0829] | **-647.5 [-835.8, -456.7]\*** | **-0.2417 [-0.3417, -0.1417]\*** |

- **Factor attribution**: Under faults, `recovery` drives the statistically significant accuracy recovery (`+7.5–8.3 pp` EM, `+7.2–8.2 pp` F1) and prevents blind Supervisor re-delegation loops (`-768.7*` tokens, `-19.17 pp*` overrun). Stacking `budget` on top of `recovery` (`full − recovery_only`) delivers an additional statistically significant **`-293.7*` tokens** reduction without statistically significant EM/F1 loss. `Joint F1` differences cross 0 across all contrasts.

### Table 3: 30-Question Real Crash-Resume Idempotency Stress Test (60 Runs)

First 30 questions of `test_120`: Stage 1 completes the 1st `researcher` delegation and triggers `SimulatedProcessCrashError` (destroying all in-memory runner objects); Stage 2 instantiates a fresh runner and resumes the same `thread_id` from disk `AsyncSqliteSaver`.

| Metric | `base` (No Idempotency / Ledger) | `full` (SQLite Idempotency + Ledger) | Delta |
|---|---:|---:|---:|
| Stage-1 Crash Triggered | 30 / 30 | 30 / 30 | Aligned |
| **True Stage-1 Key Duplicate Exec Rate (SQLite Audit)** | **100.0% (30/30)** | **0.0% (0/30)** | **-100.0 pp** |
| Stage-1 Duplicate Subagent / MCP Calls | 30 / 66 | **0 / 0** | **-100%** |
| Budget Ledger Consistent Rate (SQLite Audit) | 0.0% (0/30) | **100.0% (30/30)** | **+100.0 pp** |
| Combined Avg Tokens (Stage 1 + Stage 2) | 6,705.3 | **4,220.6** | **-37.1% (-2,484.7)** |
| Answer EM / Answer F1 | 0.3667 / 0.4887 | **0.4000 / 0.5354** | +3.33 pp / +4.67 pp |
| Wall Time (Stage 1 + Stage 2, `concurrency=4`) | 84.37s | **56.39s** | -33.2% |

> **Metric transparency note**: In the archived Phase 2B JSON ([`results/phase2b_summary.json`](results/phase2b_summary.json)), the pre-refactor script used a coarse check (`stage2_executed_subagent_calls > 0`) that conservatively flagged `3/30` (`10.0%`) in `full` (`idx=7, 13, 25`; `7,915` tokens vs `base`'s `68,314`, `-88.4%`). Direct inspection of the disk SQLite `delegation_results` and `budget_ledger` tables confirmed that all `30/30` Stage-1 keys (`d1`) hit cache with **0% duplicate execution** and **100% ledger consistency**—those 3 Stage-2 executions were legitimate brand-new 2nd-hop delegations (`d2`, distinct `idempotency_key`s). `scripts/run_crash_resume_eval.py` now separates `duplicate_key_subagent_calls` from `legitimate_new_hop_calls` directly at the SQLite key level.

### Honest Failure Boundaries & Design Trade-offs

1. **15.0% soft SLA overrun in `full_fault` (`18/120`, `5,056–7,270` tokens)**: When `_BudgetGuardMiddleware` halts new subagent delegations at the 5,000-token threshold, the harness intentionally preserves one final Supervisor synthesis turn (~900–1,200 tokens) so the agent emits a complete `FINAL ANSWER` instead of aborting to an empty string.
2. **Tight 5k budget recall trade-off on 2-hop `bridge` questions**: On `bridge` questions (`n=80`), `full_clean` Answer F1 is `0.4428` vs `base_clean` `0.4794` (`-3.66 pp`, bootstrap CI crosses 0), and 15 of the 67 `EM=0` questions in `full_fault` triggered budget degradation—showing that a hard 5k cap occasionally truncates deep 2nd-hop exploration.
3. **8B model citation-format noise & retrieval errors**: `SP F1` stays around `0.305–0.343` across all arms (driving non-significant `Joint F1` deltas) because `Qwen3-8B` frequently omits exact sentence indices; among the 67 `EM=0` cases in `full_fault`, 23 are partial matches (`F1 > 0`) and 44 are `F1 = 0` (mainly BM25 first-hop recall misses or non-thinking multi-hop reasoning errors).

---

## Quickstart

Tested with Python 3.11–3.13 and `deepagents` 0.7.56–0.7.57 (`<0.8`).

### 1. Install & Run Offline Verification (0 GPU, ~20s)

```bash
pip install -e ".[dev]"
ruff check src tests scripts
pytest -v
```

### 2. Reproduce HotpotQA Splits & Live Evaluation

```bash
# 1. Generate frozen disjoint dev_20 (20) & test_120 (120) splits (seed=42)
python scripts/prepare_hotpot_splits.py \
  --input data/hotpot_dev_distractor_v1.json \
  --out-dir data \
  --manifest data/splits_manifest.json

# 2. Run 2x2 ablation against an OpenAI-compatible vLLM endpoint (e.g., Qwen3-8B)
python scripts/run_hotpot_eval.py \
  --split data/test_120.json \
  --modes base budget_only recovery_only full \
  --fault-mode fault \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3-8b \
  --concurrency 6 \
  --budget-tokens 5000 \
  --disable-thinking \
  --out-dir outputs/phase2b

# 3. Run two-stage real Crash-Resume idempotency stress test
python scripts/run_crash_resume_eval.py \
  --split data/test_120.json \
  --modes base full \
  --max-questions 30 \
  --concurrency 4 \
  --budget-tokens 5000 \
  --out-dir outputs/phase2b/crash_resume

# 4. Compute paired Bootstrap 95% CIs (4,000 replicates, seed=0) & question-type slices
python scripts/analyze_phase2b.py \
  --outputs-dir outputs/phase2b \
  --out-json outputs/phase2b/phase2b_summary.json
```

---

## Repository Layout

```text
langgraph-mcp-harness/
├── src/harness_runtime/
│   ├── schemas.py          # RunBudget, TaskStatus, AblationMode, DelegationResult, FaultPlan
│   ├── budget.py           # SharedBudgetManager (asyncio.Lock + SQLite WAL ledger)
│   ├── delegation.py       # ReliableDelegationExecutor (retry/timeout/idempotency/control-flow)
│   ├── context_guard.py    # Head-tail clipping, duplicate folding, anchor pinning
│   ├── mcp_server.py       # Official MCP 2.x HotpotQA read-only server + FaultInjector
│   ├── mcp_client.py       # Real mcp.ClientSession LangChain async tool adapter
│   ├── graph_runner.py     # create_deep_agent + AsyncSqliteSaver + 4-mode ablation runner
│   └── eval_hotpot.py      # Official HotpotQA EM/F1/SP/Joint F1 & paired Bootstrap CI
├── scripts/
│   ├── prepare_hotpot_splits.py
│   ├── run_hotpot_eval.py
│   ├── run_crash_resume_eval.py
│   └── analyze_phase2b.py
├── tests/                  # 25 offline unit/integration tests (0 GPU)
├── results/                # phase2b_summary.json + audit/reproduction notes
├── data/splits_manifest.json
└── docs/UPSTREAM_SOURCE_MAP.md
```

## License

[MIT](LICENSE)
