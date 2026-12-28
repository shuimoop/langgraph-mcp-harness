"""Offline unit tests for ContextGuard clipping, deduplication, and anchor retention."""

from __future__ import annotations

from harness_runtime.context_guard import ContextGuard, ContextGuardConfig


def test_oversized_tool_output_clipped_with_metadata() -> None:
    guard = ContextGuard(
        ContextGuardConfig(max_tool_output_chars=300, head_chars=120, tail_chars=80)
    )
    payload = "HEAD_" + ("A" * 500) + "_TAIL"
    clipped = guard.clip_tool_output(payload, tool_name="read_passage")

    assert clipped.startswith("HEAD_")
    assert clipped.endswith("_TAIL")
    assert "TRUNCATED" in clipped
    assert "tool=read_passage" in clipped
    assert f"original_chars={len(payload)}" in clipped
    assert "omitted_chars=" in clipped
    assert len(clipped) < len(payload)


def test_duplicate_observations_are_folded() -> None:
    guard = ContextGuard()
    repeated = (
        "Evidence paragraph about Marie Curie winning two Nobel Prizes "
        "in Physics and Chemistry."
    )
    msgs = [
        {"role": "tool", "name": "search_passages", "content": repeated},
        {"role": "assistant", "content": "Checking again."},
        {"role": "tool", "name": "search_passages", "content": repeated},
    ]
    folded = guard.fold_duplicate_observations(msgs)
    assert folded[0]["content"] == repeated
    assert "DUPLICATE_OBSERVATION_FOLDED" in folded[2]["content"]
    assert "first_index=0" in folded[2]["content"]


def test_system_anchors_survive_budget_window_compression() -> None:
    guard = ContextGuard(
        ContextGuardConfig(
            max_tool_output_chars=500,
            token_budget_threshold=120,
            keep_recent_messages=2,
            anchor_prefix="[ANCHOR]",
        )
    )
    anchor_text = "[ANCHOR] Never fabricate citations; answer concisely."
    messages = [
        {"role": "system", "content": "System policy: stay strictly factual."},
        {"role": "user", "content": anchor_text},
    ]
    for i in range(10):
        messages.append({"role": "user", "content": f"Turn {i}: " + ("context " * 20)})

    guarded = guard.guard_messages(messages, system_anchors=["[ANCHOR] Hard budget limit active."])
    contents = [m["content"] for m in guarded]

    # All system and [ANCHOR] messages must survive compression.
    assert "System policy: stay strictly factual." in contents
    assert anchor_text in contents
    assert "[ANCHOR] Hard budget limit active." in contents
    # Summary placeholder inserted and last 2 turns kept.
    assert any("HISTORY_SUMMARY" in c for c in contents)
    assert any("Turn 9:" in c for c in contents)
    assert any("Turn 8:" in c for c in contents)
    assert not any("Turn 0:" in c for c in contents)
