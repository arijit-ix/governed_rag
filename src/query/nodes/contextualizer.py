"""Node 1: turn-1 skip check + Query Contextualizer (specs/03 §2)."""

from __future__ import annotations

import time
from typing import Any

from src.adapters.observability.tracing import set_span_attributes, start_span
from src.query.context import QueryContext
from src.query.nodes.telemetry import state_attributes, token_attributes
from src.query.state import QueryState


async def contextualize(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    history = state.get("conversation_history") or []
    user_message = state["user_message"]
    with start_span("query.contextualize", **state_attributes(state, ctx)) as span:
        if not history:
            span.set_attribute("skipped", True)
            return {"standalone_query": user_message}

        recent = history[-5:]
        prompt = ctx.render_prompt(
            ctx.config.prompts.contextualizer,
            history=recent,
            user_message=user_message,
        )
        started = time.perf_counter()
        raw = await ctx.llm.chat(
            [{"role": "user", "content": prompt}],
            model=ctx.config.models.contextualizer,
            temperature=0.0,
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000))
        standalone = raw.strip().strip('"').strip("'").strip()
        if not standalone:
            standalone = user_message
        set_span_attributes(
            span,
            {
                "model_name": ctx.config.models.contextualizer,
                "latency_ms": latency_ms,
                "skipped": False,
                **token_attributes(prompt, raw),
            },
        )
        return {"standalone_query": standalone}
