"""Core Pydantic schemas for budgets, delegation, fault injection, and evaluation."""

from __future__ import annotations

import hashlib
import random
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class TaskStatus(StrEnum):
    """Lifecycle status for a delegated subtask."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"


class AblationMode(StrEnum):
    """2x2 ablation configuration switches for the runtime harness."""

    BASE = "base"
    BUDGET_ONLY = "budget_only"
    RECOVERY_ONLY = "recovery_only"
    FULL = "full"

    @property
    def budget_enabled(self) -> bool:
        return self in {AblationMode.BUDGET_ONLY, AblationMode.FULL}

    @property
    def recovery_enabled(self) -> bool:
        return self in {AblationMode.RECOVERY_ONLY, AblationMode.FULL}


class RunBudget(BaseModel):
    """Hard resource limits shared across a parent agent and its subagents."""

    max_tokens: int = Field(gt=0, description="Total input+output token cap for the run.")
    max_tool_calls: int = Field(gt=0, description="Maximum tool invocations allowed.")
    max_delegations: int = Field(ge=0, description="Maximum subagent delegations allowed.")
    deadline_seconds: float = Field(gt=0.0, description="Wall-clock deadline in seconds.")


class DelegationResult(BaseModel):
    """Structured outcome returned by ReliableDelegationExecutor."""

    task_id: str
    idempotency_key: str
    status: TaskStatus
    content: str = ""
    attempts: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    error_type: str | None = None


class FaultType(StrEnum):
    """Supported deterministic fault categories."""

    TRANSIENT_TOOL_ERROR = "transient_tool_error"
    TIMEOUT_DELAY = "timeout_delay"
    EMPTY_RESPONSE = "empty_response"
    NODE_INTERRUPT = "node_interrupt"


class FaultRule(BaseModel):
    """Single fault trigger targeting a tool/node at specific 1-based call indices."""

    target: str = Field(description="Tool name, subagent name, or graph node name.")
    fault_type: FaultType
    trigger_calls: list[int] = Field(
        default_factory=lambda: [1],
        description="1-based call indices on which to fire this fault.",
    )
    delay_seconds: float = Field(default=0.0, ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    message: str = "Injected deterministic fault"


class FaultPlan(BaseModel):
    """Deterministic fault-injection schedule driven by seed and per-target call index."""

    seed: int = 42
    rules: list[FaultRule] = Field(default_factory=list)

    def match(self, target: str, call_index: int) -> FaultRule | None:
        """Return the first matching rule for `(target, call_index)`, deterministically."""
        for idx, rule in enumerate(self.rules):
            if rule.target != target or call_index not in rule.trigger_calls:
                continue
            if rule.probability >= 1.0:
                return rule
            if rule.probability <= 0.0:
                continue
            digest = hashlib.sha256(
                f"{self.seed}:{target}:{call_index}:{idx}".encode()
            ).hexdigest()
            rng = random.Random(int(digest[:16], 16))
            if rng.random() < rule.probability:
                return rule
        return None


class EvalConfig(BaseModel):
    """Evaluation settings for HotpotQA 2x2 ablation runs."""

    dataset_path: str
    ablation: AblationMode = AblationMode.FULL
    seed: int = 42
    max_examples: int | None = Field(default=None, gt=0)
    bootstrap_resamples: int = Field(default=1000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    split: Literal["distractor_dev", "distractor_train", "synthetic"] = "distractor_dev"
