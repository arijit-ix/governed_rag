"""Node 6: Single-Step Answer Generator (specs/03 §2).

One LLM call over chunks labeled `[C1]..[C8]` with the inline marker contract
`[C<n> | "exact anchor copied verbatim"]`. Repair retries pass the draft and structured
`citation_errors` so only failing citations are fixed.
"""

from __future__ import annotations

import time
from typing import Any

from src.adapters.observability.tracing import set_span_attributes, start_span
from src.query.context import QueryContext
from src.query.nodes.telemetry import state_attributes, token_attributes
from src.query.state import QueryState


async def generate_answer(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    chunks = list(state.get("retrieved_chunks") or [])
    top_k = ctx.config.retrieval.top_k_rerank
    retries = int(state.get("citation_retries") or 0)
    with start_span(
        "query.generate",
        **state_attributes(state, ctx),
        citation_retries=retries,
        attempt=retries + 1,
        chunks=min(len(chunks), top_k),
    ) as span:
        prompt = ctx.render_prompt(
            ctx.config.prompts.generator,
            chunks=chunks[:top_k],
            citation_errors=state.get("citation_errors") or [],
            draft_answer=state.get("draft_answer") or "",
            standalone_query=state.get("standalone_query") or state["user_message"],
            conversation_history=state.get("conversation_history") or [],
        )
        started = time.perf_counter()
        raw = await ctx.llm.chat(
            [{"role": "user", "content": prompt}],
            model=ctx.config.models.generator,
            temperature=0.0,
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000))
        draft = raw.strip()
        set_span_attributes(
            span,
            {
                "model_name": ctx.config.models.generator,
                "latency_ms": latency_ms,
                **token_attributes(prompt, draft),
            },
        )
        return {"draft_answer": draft}
