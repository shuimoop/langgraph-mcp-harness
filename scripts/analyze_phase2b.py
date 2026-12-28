"""Phase 2B statistical analyzer: 8-arm summary, 4000-rep paired bootstrap, and type slices."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from harness_runtime.eval_hotpot import paired_bootstrap_ci

ARMS = [
    ("base", "clean"),
    ("budget_only", "clean"),
    ("recovery_only", "clean"),
    ("full", "clean"),
    ("base", "fault"),
    ("budget_only", "fault"),
    ("recovery_only", "fault"),
    ("full", "fault"),
]

CONTRASTS = [
    ("clean", "budget_only", "base"),
    ("clean", "recovery_only", "base"),
    ("clean", "full", "base"),
    ("fault", "budget_only", "base"),
    ("fault", "recovery_only", "base"),
    ("fault", "full", "base"),
    ("fault", "full", "recovery_only"),
    ("fault", "full", "budget_only"),
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _summarize_rows(
    rows: list[dict[str, Any]], *, wall_time_s: float | None = None
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_examples": 0}
    em_list = [float(r["metrics"]["em"]) for r in rows]
    f1_list = [float(r["metrics"]["f1"]) for r in rows]
    sp_f1_list = [float(r["metrics"]["sp_f1"]) for r in rows]
    jf1_list = [float(r["metrics"]["joint_f1"]) for r in rows]

    outcomes = [r.get("outcome") or {} for r in rows]
    tokens = [float(o.get("total_tokens", 0)) for o in outcomes]
    latencies = [float(o.get("elapsed_s", 0.0)) for o in outcomes]
    mcp_calls = [float(o.get("mcp_tool_calls", 0)) for o in outcomes]

    delegated = sum(1 for o in outcomes if o.get("delegated"))
    recovered = sum(1 for o in outcomes if o.get("recovered"))
    overrun = sum(1 for o in outcomes if o.get("budget_overrun"))
    degraded = sum(1 for o in outcomes if o.get("budget_degraded"))
    dup_exec = sum(1 for o in outcomes if o.get("duplicate_exec"))
    err_counts = Counter(str(r["error_type"]) for r in rows if r.get("error_type") is not None)

    correct_em = sum(1 for e in em_list if e >= 1.0)
    total_tok_sum = sum(tokens)
    tokens_per_correct = round(total_tok_sum / correct_em, 1) if correct_em > 0 else None

    return {
        "n_examples": n,
        "answer_em": round(sum(em_list) / n, 4),
        "answer_f1": round(sum(f1_list) / n, 4),
        "sp_f1": round(sum(sp_f1_list) / n, 4),
        "joint_f1": round(sum(jf1_list) / n, 4),
        "delegation_rate": round(delegated / n, 4),
        "recovery_rate": round(recovered / n, 4),
        "budget_overrun_rate": round(overrun / n, 4),
        "budget_degraded_rate": round(degraded / n, 4),
        "duplicate_exec_rate": round(dup_exec / n, 4),
        "avg_tokens": round(total_tok_sum / n, 1),
        "med_tokens": round(_percentile(tokens, 0.50), 1),
        "p95_tokens": round(_percentile(tokens, 0.95), 1),
        "max_tokens": round(max(tokens), 1),
        "tokens_per_correct_em": tokens_per_correct,
        "avg_mcp_tool_calls": round(sum(mcp_calls) / n, 2),
        "p95_latency_s": round(_percentile(latencies, 0.95), 3),
        "wall_time_s": wall_time_s,
        "error_count": sum(err_counts.values()),
        "error_breakdown": dict(err_counts),
    }


def _metric_map(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        qid = str(r["qid"])
        o = r.get("outcome") or {}
        if metric == "answer_em":
            out[qid] = float(r["metrics"]["em"])
        elif metric == "answer_f1":
            out[qid] = float(r["metrics"]["f1"])
        elif metric == "joint_f1":
            out[qid] = float(r["metrics"]["joint_f1"])
        elif metric == "total_tokens":
            out[qid] = float(o.get("total_tokens", 0.0))
        elif metric == "budget_overrun":
            out[qid] = 1.0 if o.get("budget_overrun") else 0.0
        elif metric == "recovery_rate":
            out[qid] = 1.0 if o.get("recovered") else 0.0
        else:
            raise ValueError(f"Unknown metric: {metric}")
    return out


def analyze_phase2b(
    outputs_dir: Path,
    *,
    n_resamples: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Load all 8 arm JSONLs, compute summary tables, paired bootstrap CIs, and type slices."""
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    by_type: dict[str, dict[str, dict[str, Any]]] = {"bridge": {}, "comparison": {}}

    for mode, fault_mode in ARMS:
        arm = f"{mode}_{fault_mode}"
        jsonl_path = outputs_dir / f"{arm}.jsonl"
        if not jsonl_path.exists():
            continue
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        summary_file = outputs_dir / f"{arm}_summary.json"
        wall_s = None
        if summary_file.exists():
            wall_s = json.loads(summary_file.read_text(encoding="utf-8")).get("wall_time_s")
        arm_rows[arm] = rows
        arm_summaries[arm] = _summarize_rows(rows, wall_time_s=wall_s)

        for qtype in ("bridge", "comparison"):
            sub = [r for r in rows if r.get("question_type") == qtype]
            by_type[qtype][arm] = _summarize_rows(sub)

    bootstrap_results: dict[str, dict[str, Any]] = {}
    metrics_to_test = [
        "answer_em",
        "answer_f1",
        "joint_f1",
        "total_tokens",
        "budget_overrun",
        "recovery_rate",
    ]
    for fault_mode, treat, base in CONTRASTS:
        t_arm = f"{treat}_{fault_mode}"
        b_arm = f"{base}_{fault_mode}"
        if t_arm not in arm_rows or b_arm not in arm_rows:
            continue
        key = f"{fault_mode}:{treat}_minus_{base}"
        bootstrap_results[key] = {}
        for m in metrics_to_test:
            res = paired_bootstrap_ci(
                _metric_map(arm_rows[b_arm], m),
                _metric_map(arm_rows[t_arm], m),
                n_resamples=n_resamples,
                confidence=0.95,
                seed=seed,
            )
            bootstrap_results[key][m] = {
                "n_paired": res.n_paired,
                "mean_diff": round(res.mean_diff, 4),
                "ci_low": round(res.ci_low, 4),
                "ci_high": round(res.ci_high, 4),
                "p_value_two_sided": round(res.p_value_two_sided, 4),
                "significant_95": (res.ci_low > 0.0) or (res.ci_high < 0.0),
            }

    crash_resume_path = outputs_dir / "crash_resume" / "crash_resume_summary.json"
    crash_resume = (
        json.loads(crash_resume_path.read_text(encoding="utf-8"))
        if crash_resume_path.exists()
        else None
    )

    return {
        "bootstrap_config": {"n_resamples": n_resamples, "seed": seed, "confidence": 0.95},
        "arms": arm_summaries,
        "paired_bootstrap": bootstrap_results,
        "by_question_type": by_type,
        "crash_resume": crash_resume,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 2B 8-arm + crash-resume outputs.")
    parser.add_argument("--outputs-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    report = analyze_phase2b(args.outputs_dir, n_resamples=args.resamples, seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote Phase 2B summary to {args.out_json} (arms={len(report['arms'])})")


if __name__ == "__main__":
    main()
