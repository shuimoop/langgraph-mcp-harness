"""Context guard: deterministic head-tail clipping, duplicate folding, and anchor preservation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field


class ContextGuardConfig(BaseModel):
    """Thresholds and retention knobs for context-window protection."""

    max_tool_output_chars: int = Field(default=4000, ge=200)
    head_chars: int = Field(default=1800, ge=50)
    tail_chars: int = Field(default=1200, ge=50)
    token_budget_threshold: int = Field(default=6000, ge=100)
    keep_recent_messages: int = Field(default=6, ge=1)
    anchor_prefix: str = "[ANCHOR]"


class ContextGuard:
    """Prevents context bloat while pinning system constraints and recent turns."""

    def __init__(self, config: ContextGuardConfig | None = None) -> None:
        self.config = config or ContextGuardConfig()

    def clip_tool_output(self, text: str, *, tool_name: str = "tool") -> str:
        """Deterministically keep head and tail of oversized tool output with omission metadata."""
        if len(text) <= self.config.max_tool_output_chars:
            return text
        head_len = min(self.config.head_chars, self.config.max_tool_output_chars // 2)
        tail_len = min(self.config.tail_chars, self.config.max_tool_output_chars - head_len)
        omitted = max(0, len(text) - head_len - tail_len)
        banner = (
            f"\n\n... [TRUNCATED tool={tool_name} omitted_chars={omitted} "
            f"original_chars={len(text)}] ...\n\n"
        )
        return f"{text[:head_len]}{banner}{text[-tail_len:]}"

    def fold_duplicate_observations(
        self, messages: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Collapse repeated identical tool observations into compact hash stubs."""
        seen: dict[tuple[str, str], int] = {}
        folded: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if msg.get("role") != "tool":
                folded.append(dict(msg))
                continue
            tool_name = str(msg.get("name", "tool"))
            content = str(msg.get("content", ""))
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:10]
            key = (tool_name, digest)
            if key in seen and len(content) > 64:
                stub = (
                    f"[DUPLICATE_OBSERVATION_FOLDED tool={tool_name} "
                    f"first_index={seen[key]} hash={digest} original_chars={len(content)}]"
                )
                copied = dict(msg)
                copied["content"] = stub
                folded.append(copied)
            else:
                seen[key] = idx
                folded.append(dict(msg))
        return folded

    @staticmethod
    def estimate_tokens(messages: Sequence[dict[str, Any]]) -> int:
        """Fast deterministic chars/4 token estimator."""
        return sum(max(1, len(str(m.get("content", ""))) // 4) for m in messages)

    def _is_pinned(self, msg: dict[str, Any]) -> bool:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        return role == "system" or content.startswith(self.config.anchor_prefix)

    def guard_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system_anchors: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Clip large tool outputs, fold duplicates, and compress history while pinning anchors."""
        clipped: list[dict[str, Any]] = []
        for msg in messages:
            copied = dict(msg)
            if copied.get("role") == "tool":
                copied["content"] = self.clip_tool_output(
                    str(copied.get("content", "")),
                    tool_name=str(copied.get("name", "tool")),
                )
            clipped.append(copied)

        working = self.fold_duplicate_observations(clipped)

        existing_contents = {str(m.get("content", "")) for m in working}
        injected_anchors = [
            {"role": "system", "content": anchor}
            for anchor in system_anchors
            if anchor not in existing_contents
        ]
        if injected_anchors:
            working = [*injected_anchors, *working]

        if self.estimate_tokens(working) <= self.config.token_budget_threshold:
            return working

        pinned = [m for m in working if self._is_pinned(m)]
        non_pinned = [m for m in working if not self._is_pinned(m)]

        keep_k = self.config.keep_recent_messages
        if len(non_pinned) <= keep_k:
            return [*pinned, *non_pinned]

        omitted = non_pinned[:-keep_k]
        recent = non_pinned[-keep_k:]
        omitted_chars = sum(len(str(m.get("content", ""))) for m in omitted)
        summary_msg = {
            "role": "system",
            "content": (
                f"[HISTORY_SUMMARY omitted_messages={len(omitted)} "
                f"omitted_chars={omitted_chars} kept_recent={len(recent)}]"
            ),
        }
        return [*pinned, summary_msg, *recent]
