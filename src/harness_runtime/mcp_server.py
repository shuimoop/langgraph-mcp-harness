"""Read-only HotpotQA retrieval MCP server built on the official MCP Python SDK."""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer

from harness_runtime.schemas import FaultPlan, FaultRule, FaultType

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class InjectedNodeInterrupt(Exception):
    """Fallback interrupt exception when langgraph.errors.GraphInterrupt is unavailable."""


class FaultInjector:
    """Deterministic per-target call counter and fault dispatcher."""

    def __init__(self, plan: FaultPlan | None = None) -> None:
        self.plan = plan or FaultPlan()
        self._counts: dict[str, int] = {}

    def next_call(self, target: str) -> tuple[int, FaultRule | None]:
        idx = self._counts.get(target, 0) + 1
        self._counts[target] = idx
        return idx, self.plan.match(target, idx)

    async def maybe_inject(self, target: str) -> tuple[bool, Any]:
        """Apply any scheduled fault for `target`.

        Returns `(short_circuited, value)` when a fault replaces the return value
        (e.g., `EMPTY_RESPONSE`), or `(False, None)` when normal execution should proceed.
        """
        _, rule = self.next_call(target)
        if rule is None:
            return False, None
        if rule.fault_type == FaultType.TRANSIENT_TOOL_ERROR:
            raise RuntimeError(rule.message)
        if rule.fault_type == FaultType.TIMEOUT_DELAY:
            if rule.delay_seconds > 0:
                await asyncio.sleep(rule.delay_seconds)
            return False, None
        if rule.fault_type == FaultType.EMPTY_RESPONSE:
            return True, ""
        if rule.fault_type == FaultType.NODE_INTERRUPT:
            try:
                from langgraph.errors import GraphInterrupt

                raise GraphInterrupt(rule.message)
            except ImportError:
                raise InjectedNodeInterrupt(rule.message) from None
        return False, None


class HotpotPassageStore:
    """In-memory BM25 index over a single HotpotQA question's context paragraphs.

    Strictly accepts only `(title, sentences)` pairs so `answer` and
    `supporting_facts` can never leak through retrieval tools.
    """

    def __init__(self, context: Sequence[tuple[str, Sequence[str]]]) -> None:
        self._passages: dict[str, list[str]] = {
            str(title): [str(s) for s in sentences] for title, sentences in context
        }
        self._doc_tokens: dict[str, list[str]] = {
            title: _tokenize(f"{title} {' '.join(sents)}")
            for title, sents in self._passages.items()
        }
        self._doc_freq: Counter[str] = Counter()
        for tokens in self._doc_tokens.values():
            for tok in set(tokens):
                self._doc_freq[tok] += 1
        self._avgdl = (
            sum(len(t) for t in self._doc_tokens.values()) / max(1, len(self._doc_tokens))
        )

    def search_passages(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Score candidate paragraphs with BM25 and return top-k titles + snippets."""
        q_tokens = _tokenize(query)
        n_docs = len(self._doc_tokens)
        if not q_tokens or n_docs == 0:
            return []

        k1, b = 1.5, 0.75
        scored: list[tuple[float, str]] = []
        for title, doc_tokens in self._doc_tokens.items():
            tf = Counter(doc_tokens)
            dl = len(doc_tokens)
            score = 0.0
            for tok in q_tokens:
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                df = self._doc_freq.get(tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / max(1.0, self._avgdl))
                score += idf * (freq * (k1 + 1.0) / denom)
            scored.append((score, title))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for score, title in scored[: max(1, top_k)]:
            sents = self._passages[title]
            snippet = " ".join(sents[:2])
            results.append({"title": title, "score": round(score, 4), "snippet": snippet})
        return results

    def read_passage(self, title: str) -> dict[str, Any]:
        """Return all sentences of a single passage by exact title."""
        if title not in self._passages:
            return {"error": "not_found", "title": title}
        sents = self._passages[title]
        numbered = "\n".join(f"[{idx}] {sent}" for idx, sent in enumerate(sents))
        return {
            "title": title,
            "sentences": list(sents),
            "numbered_text": numbered,
            "text": " ".join(sents),
        }


class HotpotMCPService:
    """Bundles an official FastMCP server with its read-only store and fault injector."""

    def __init__(
        self,
        context: Sequence[tuple[str, Sequence[str]]],
        *,
        fault_plan: FaultPlan | None = None,
        server_name: str = "hotpot-readonly-retriever",
    ) -> None:
        self.store = HotpotPassageStore(context)
        self.injector = FaultInjector(fault_plan)
        self.mcp = MCPServer(server_name)
        self._register_tools()

    def _register_tools(self) -> None:
        @self.mcp.tool()
        async def search_passages(query: str, top_k: int = 3) -> list[dict[str, Any]] | str:
            """Search candidate HotpotQA paragraphs by lexical/BM25 relevance."""
            short, value = await self.injector.maybe_inject("search_passages")
            if short:
                return value
            return self.store.search_passages(query=query, top_k=top_k)

        @self.mcp.tool()
        async def read_passage(title: str) -> dict[str, Any] | str:
            """Read a full HotpotQA paragraph by exact title."""
            short, value = await self.injector.maybe_inject("read_passage")
            if short:
                return value
            return self.store.read_passage(title=title)

        self.search_passages = search_passages
        self.read_passage = read_passage


def create_hotpot_mcp_server(
    context: Sequence[tuple[str, Sequence[str]]],
    *,
    fault_plan: FaultPlan | None = None,
    server_name: str = "hotpot-readonly-retriever",
) -> HotpotMCPService:
    """Create a read-only HotpotQA MCP retrieval service with optional fault injection."""
    return HotpotMCPService(context=context, fault_plan=fault_plan, server_name=server_name)
