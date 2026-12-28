# Phase 2B Results & Raw Trajectory Audit Guide

This directory holds the aggregate statistics backing every number in the root `README.md`:

- [`phase2b_summary.json`](./phase2b_summary.json) — machine-readable aggregate metrics, paired bootstrap 95% confidence intervals (4,000 replicates, `seed=0`, clustered by `qid`), `bridge` / `comparison` slices, and Crash-Resume summary.

## Raw Trajectories (1,020 Real Runs)

The full per-run trajectories (every question, tool call, token usage record, and failure log) are published as a release asset rather than committed to Git history:

- **Asset**: [`phase2b_trajectories_1020.tar.gz`](https://github.com/shuimoop/langgraph-mcp-harness/releases/download/v0.1.0/phase2b_trajectories_1020.tar.gz) (in the [`v0.1.0` release](https://github.com/shuimoop/langgraph-mcp-harness/releases/tag/v0.1.0))
- **Contents**:
  - 8 main-ablation JSONL files (`{base, budget_only, recovery_only, full}_{clean, fault}.jsonl`, 120 lines each = **960 runs**), each with its `*_summary.json`.
  - 2 Crash-Resume JSONL files under `crash_resume/` (`crash_resume_base.jsonl`, `crash_resume_full.jsonl`, 30 lines each = **60 runs**), plus `crash_resume_summary.json`.
  - Combined per-fault-mode summaries (`combined_clean.json`, `combined_fault.json`) and the original `phase2b_summary.json`.
- Total: **1,020 end-to-end runs** (8 × 120 + 2 × 30 = 1,020 JSONL records).

## Independent Reproduction Check

From the repository root (after `pip install -e ".[dev]"`), extract the release archive so that `outputs/phase2b/` contains the files above, then run:

```bash
python scripts/analyze_phase2b.py \
  --outputs-dir outputs/phase2b \
  --out-json outputs/phase2b/recomputed_summary.json \
  --resamples 4000 \
  --seed 0
```

On 2026-12-28 we re-ran this analyzer from a fresh download of the archived JSONL files. The recomputed `bootstrap_config`, `arms`, `paired_bootstrap`, `by_question_type`, and `crash_resume` sections matched the original `phase2b_summary.json` **field-for-field with exact equality** (all 4,000 bootstrap resamples reproduce deterministically).

The only difference in the copy of `phase2b_summary.json` tracked in `results/` is cosmetic: the two `crash_resume.*.jsonl_path` fields were rewritten from absolute server paths to archive-relative paths (`crash_resume/crash_resume_*.jsonl`).

## Metric Transparency Note: Crash-Resume Duplicate Execution

In the archived Phase 2B run, `scripts/run_crash_resume_eval.py` classified a Stage-2 subagent execution as a "duplicate" whenever Stage 2 executed any subagent call after resuming (`executed_subagent_calls > 0`). That coarse rule flagged **3/30 (`10.0%`)** cases in `full` (`idx = 7, 13, 25`) and reported `budget_ledger_consistent_rate = 0.9`.

Post-hoc audit of the on-disk SQLite `delegation_results` and `budget_ledger` tables confirmed:

- All **30/30** Stage-1 completed idempotency keys (`d1`) hit the SQLite result cache on Stage 2 in `full`: **0 duplicate executions of Stage-1 keys** and **100% ledger consistency**.
- Those 3 Stage-2 executions were **legitimate new second-hop delegations** (new idempotency keys `d2`) launched by the Supervisor after consuming the cached `d1` result.
- `base` genuinely re-executed the Stage-1 subagent call in **30/30** cases (**66 duplicate MCP calls**).

`scripts/run_crash_resume_eval.py` and `src/harness_runtime/graph_runner.py` now separate `duplicate_key_subagent_calls` from `legitimate_new_hop_calls` directly by comparing SQLite idempotency keys at execution time (covered by an offline unit test). The historical script output is preserved unedited in `crash_resume/crash_resume_summary.json` and `results/phase2b_summary.json` for full auditability.
