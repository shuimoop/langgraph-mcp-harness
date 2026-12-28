"""HotpotQA Distractor loader, official EM/F1/Joint-F1 metrics, and paired bootstrap CI."""

from __future__ import annotations

import json
import random
import re
import string
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EXCLUDE_PUNCT = set(string.punctuation)


class HotpotExample(BaseModel):
    """Single HotpotQA Distractor example."""

    qid: str
    question: str
    answer: str
    question_type: str = ""
    supporting_facts: list[tuple[str, int]] = Field(default_factory=list)
    context: list[tuple[str, list[str]]] = Field(default_factory=list)


class ExampleMetrics(BaseModel):
    """Official HotpotQA per-example metrics."""

    em: float
    f1: float
    prec: float
    recall: float
    sp_em: float
    sp_f1: float
    joint_em: float
    joint_f1: float


class RunTelemetry(BaseModel):
    """Per-example runtime reliability telemetry for 2x2 ablation reporting."""

    qid: str
    metrics: ExampleMetrics
    delegated: bool = False
    recovered: bool = False
    budget_overrun: bool = False
    duplicate_exec: bool = False


class AblationSummary(BaseModel):
    """Aggregated quality and reliability metrics for one ablation arm."""

    n_examples: int
    em: float
    f1: float
    joint_f1: float
    delegation_rate: float
    recovery_rate: float
    budget_overrun_rate: float
    duplicate_exec_rate: float


class BootstrapSummary(BaseModel):
    """Question-clustered paired bootstrap confidence interval."""

    n_paired: int
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float


def load_hotpot_distractor(
    path: str | Path, *, max_examples: int | None = None
) -> list[HotpotExample]:
    """Load HotpotQA Distractor JSON into typed `HotpotExample` records."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if max_examples is not None:
        raw = raw[:max_examples]
    examples: list[HotpotExample] = []
    for item in raw:
        examples.append(
            HotpotExample(
                qid=str(item["_id"]),
                question=str(item["question"]),
                answer=str(item["answer"]),
                question_type=str(item.get("type", "")),
                supporting_facts=[(str(t), int(i)) for t, i in item.get("supporting_facts", [])],
                context=[
                    (str(title), [str(s) for s in sents])
                    for title, sents in item.get("context", [])
                ],
            )
        )
    return examples


_FINAL_ANSWER_RE = re.compile(r"FINAL\s+ANSWER\s*:\s*(.+)", re.IGNORECASE)
_SUPPORTING_FACTS_RE = re.compile(r"SUPPORTING\s+FACTS\s*:\s*(.+)", re.IGNORECASE)
_SP_ITEM_RE = re.compile(r"([^;\[\]\n]+?)\s*\[\s*(\d+)\s*\]")


def parse_prediction(raw_text: str) -> tuple[str, list[tuple[str, int]]]:
    """Extract `(answer, supporting_facts)` from a Supervisor's final response."""
    cleaned = raw_text.strip()
    if not cleaned:
        return "", []

    answer = ""
    ans_match = _FINAL_ANSWER_RE.search(cleaned)
    if ans_match:
        answer = ans_match.group(1).strip()
        answer = re.split(r"\s+SUPPORTING\s+FACTS\s*:", answer, flags=re.IGNORECASE)[0].strip()
    else:
        non_empty_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        answer = non_empty_lines[-1] if non_empty_lines else ""

    sp_list: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    sp_match = _SUPPORTING_FACTS_RE.search(cleaned)
    sp_region = sp_match.group(1) if sp_match else cleaned
    for title_raw, idx_str in _SP_ITEM_RE.findall(sp_region):
        title = title_raw.strip(" -*•,;")
        if not title:
            continue
        pair = (title, int(idx_str))
        if pair not in seen:
            seen.add(pair)
            sp_list.append(pair)
    return answer, sp_list


def normalize_answer(text: str) -> str:
    """Official HotpotQA text normalization (lowercase, strip articles/punctuation/whitespace)."""
    lowered = text.lower()
    no_punc = "".join(ch for ch in lowered if ch not in _EXCLUDE_PUNCT)
    no_articles = _ARTICLES_RE.sub(" ", no_punc)
    return " ".join(no_articles.split())


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Official HotpotQA Exact Match (1.0 or 0.0)."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Official HotpotQA Answer (f1, precision, recall) with yes/no/noanswer guard."""
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)
    if norm_pred in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
        return 0.0, 0.0, 0.0
    if norm_gold in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
        return 0.0, 0.0, 0.0

    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return f1, precision, recall


def sp_metrics(
    pred_sp: Sequence[tuple[str, int]],
    gold_sp: Sequence[tuple[str, int]],
) -> tuple[float, float, float, float]:
    """Official HotpotQA Supporting Facts (em, f1, precision, recall)."""
    cur_sp = set(pred_sp)
    gold_set = set(gold_sp)
    tp = len(cur_sp & gold_set)
    fp = len(cur_sp - gold_set)
    fn = len(gold_set - cur_sp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
    em = 1.0 if (fp + fn == 0 and len(gold_set) > 0) else 0.0
    return em, f1, prec, recall


def score_hotpot_example(
    pred_answer: str,
    gold_answer: str,
    pred_sp: Sequence[tuple[str, int]] = (),
    gold_sp: Sequence[tuple[str, int]] = (),
) -> ExampleMetrics:
    """Compute Answer EM/F1, Supporting Facts EM/F1, and Joint EM/F1."""
    em = exact_match_score(pred_answer, gold_answer)
    f1, prec, recall = f1_score(pred_answer, gold_answer)
    sp_em, sp_f1, sp_prec, sp_recall = sp_metrics(pred_sp, gold_sp)
    joint_em = em * sp_em
    joint_prec = prec * sp_prec
    joint_recall = recall * sp_recall
    joint_f1 = (
        2.0 * joint_prec * joint_recall / (joint_prec + joint_recall)
        if (joint_prec + joint_recall) > 0
        else 0.0
    )
    return ExampleMetrics(
        em=em,
        f1=f1,
        prec=prec,
        recall=recall,
        sp_em=sp_em,
        sp_f1=sp_f1,
        joint_em=joint_em,
        joint_f1=joint_f1,
    )


def summarize_ablation_run(records: Sequence[RunTelemetry]) -> AblationSummary:
    """Aggregate quality and runtime reliability rates over a set of examples."""
    n = len(records)
    if n == 0:
        return AblationSummary(
            n_examples=0,
            em=0.0,
            f1=0.0,
            joint_f1=0.0,
            delegation_rate=0.0,
            recovery_rate=0.0,
            budget_overrun_rate=0.0,
            duplicate_exec_rate=0.0,
        )
    return AblationSummary(
        n_examples=n,
        em=sum(r.metrics.em for r in records) / n,
        f1=sum(r.metrics.f1 for r in records) / n,
        joint_f1=sum(r.metrics.joint_f1 for r in records) / n,
        delegation_rate=sum(int(r.delegated) for r in records) / n,
        recovery_rate=sum(int(r.recovered) for r in records) / n,
        budget_overrun_rate=sum(int(r.budget_overrun) for r in records) / n,
        duplicate_exec_rate=sum(int(r.duplicate_exec) for r in records) / n,
    )


def paired_bootstrap_ci(
    baseline_by_qid: dict[str, float],
    treatment_by_qid: dict[str, float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapSummary:
    """Compute question-clustered paired bootstrap CI for `treatment - baseline`."""
    shared_qids = sorted(set(baseline_by_qid) & set(treatment_by_qid))
    if not shared_qids:
        raise ValueError("No overlapping question IDs between baseline and treatment.")

    diffs = [treatment_by_qid[q] - baseline_by_qid[q] for q in shared_qids]
    n = len(diffs)
    observed_mean = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()

    alpha = 1.0 - confidence
    low_idx = max(0, int(alpha / 2.0 * n_resamples))
    high_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))

    le_zero = sum(1 for m in boot_means if m <= 0.0) / n_resamples
    ge_zero = sum(1 for m in boot_means if m >= 0.0) / n_resamples
    p_val = min(1.0, 2.0 * min(le_zero, ge_zero))

    return BootstrapSummary(
        n_paired=n,
        mean_diff=observed_mean,
        ci_low=boot_means[low_idx],
        ci_high=boot_means[high_idx],
        p_value_two_sided=p_val,
    )
