# 03. Query Pipeline, System 1 Control Flow & Citation Validation

## 1. LangGraph State Schema (`src/query/state.py`)

The query service is a FastAPI application wrapping a compiled LangGraph `StateGraph`. The FastAPI entry layer resolves the active `(version_id, collection_id)` tuple once per request from `index_versions` (`WHERE domain_name = $1 AND is_active = TRUE`) and seeds both into state: `active_version_id` for OTEL/evals and `active_collection_id` for every `SearchBackend` call. Every execution carries explicit budgets, decision telemetry, and retry counters in state:

```python
from typing import Any, Literal, TypedDict

class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    section_path: list[str]
    page_numbers: list[int]
    content: str
    rerank_score: float

class CitationError(TypedDict):
    chunk_id: str
    anchor_phrase: str
    best_score: float
    reason: Literal["unknown_chunk_id", "low_similarity", "malformed_marker"]

class QueryState(TypedDict):
    # Input & Session
    trace_id: str
    domain_name: str
    active_version_id: str
    active_collection_id: str
    user_message: str
    conversation_history: list[dict[str, str]]
    filters: dict[str, Any]
    start_time_ms: int

    # Contextualization & System 1 Front-Door Gate
    standalone_query: str
    is_injection: bool
    injection_prob: float
    domain_route: Literal["in_domain", "out_of_domain", "chitchat"]
    route_confidence: float
    needs_retrieval: bool

    # Corrective Retrieval Loop
    search_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    seen_chunk_ids: list[str]
    sufficiency_status: Literal["sufficient", "needs_expansion", "insufficient"]
    expand_chunk_ids: list[str]
    search_loops: int

    # Single-Step Generation & Deterministic Citation Loop
    draft_answer: str
    citation_errors: list[CitationError]
    citation_retries: int
    final_answer: str
    citations_valid: bool
    refusal_reason: str | None
```

---

## 2. Node-by-Node Execution Flow

### Node 1: Turn-1 Skip Check & Query Contextualizer
* **Fast Path (Turn 1):** If `len(conversation_history) == 0`, skip the LLM completely and set `standalone_query = user_message`.
* **Follow-Up Turns (Turn 2+):** Invoke a small, fast LLM via LiteLLM (`nvidia_nim/meta/llama-3.1-8b-instruct`) with the last 3–5 conversation turns plus `user_message` to resolve coreferences into a self-contained search query.
  * *Example:* History: *"Who is the accounting acquirer in a business combination?"* + Follow-up: *"What are the responsibilities of such an acquirer?"* -> `standalone_query`: *"What are the responsibilities of an accounting acquirer in a business combination?"*

### Node 2: System 1 Front-Door Gate (Single Parallel Jev Call)
Before touching the search index or the primary LLM, send `standalone_query` (plus recent turn context) to `DecisionClient` (`JevClient`) with **three parallel typed questions in one request**:
1. **`is_injection` (`Noul`):** Checks for direct prompt injection or jailbreak attempts.
2. **`domain_route` (`Choice`):** Evaluates against the plain-English `routing.policy` in `domain.yaml` across `["in_domain", "out_of_domain", "chitchat"]`, returning calibrated probabilities and overall confidence.
3. **`needs_retrieval` (`Noul`, turns 2+ only):** Determines whether the follow-up requires fresh document retrieval or can be answered from prior conversation context (e.g., *"summarize that in 3 bullets"*). On turn 1 (`len(conversation_history) == 0`) this question is omitted from the parallel call and `needs_retrieval` is initialized to `True`.

*Routing:*
* `is_injection == True` (prob >= threshold) -> immediate security refusal (logged to OTEL).
* `domain_route != "in_domain"` or `route_confidence < min_confidence` -> configurable out-of-domain refusal (zero search/LLM cost).
* `needs_retrieval == False` -> skip retrieval and route directly to Answer Generator with conversation history.

### Node 3: Hybrid Search & LiteLLM Rerank
1. Embed `standalone_query` via LiteLLM (`nvidia_nim/nvidia/nv-embedqa-e5-v5`, `input_type="query"`).
2. Query `SearchBackend.search(active_collection_id, query, query_vector, filters, top_k=50)` with **`has_injection = false` hardcoded** alongside any user/domain metadata filters.
3. Deduplicate against `seen_chunk_ids` and rerank with `litellm.rerank()` using NVIDIA NIM (`nvidia_nim/nvidia/llama-3_2-nv-rerankqa-1b-v2` or `nvidia_nim/ranking/nvidia/llama-3.2-nv-rerankqa-1b-v2` depending on endpoint) down to `top_k_rerank` (default 8).

### Node 4: Rerank Fast Path & System 1 Sufficiency Grader
To protect p95 latency, avoid calling even System 1 when the reranker signal is unambiguous:
* **High Confidence (`top_1_score >= 0.80`):** Bypass grader -> route directly to **Answer Generator**.
* **Low Confidence (`max_score < 0.25`):** Bypass grader -> route directly to **Query Reformulator** (if `search_loops < max_search_loops` and within `latency_budget_ms`). If either budget is exhausted, apply the unified fallback in Node 5B.
* **Ambiguous Middle Band (`0.25 <= top_1_score < 0.80`):** Call `DecisionClient` (Jev) with `standalone_query` + top-k chunk excerpts as `state` and a `Choice` question:
  * `sufficient`: The retrieved passages contain enough evidence to answer the question.
  * `needs_expansion`: Relevant passages are present, but key context appears cut off or references adjacent paragraphs.
  * `insufficient`: The retrieved passages do not answer the question; a new search query is needed.

### Node 5A: Neighbor Chunk Expansion (`needs_expansion`)
No new vector search required. Call `SearchBackend.get_neighbor_chunks(active_collection_id, doc_id, [chunk_index - 1, chunk_index + 1])` for the top retrieved chunks (still enforcing `has_injection = false`), merge them into `retrieved_chunks` in document order, and proceed to **Answer Generator**.

### Node 5B: Query Reformulator (`insufficient`) & Unified Fallback
If `search_loops < max_search_loops` (default 2) and `(now_ms - start_time_ms) < latency_budget_ms` (default 6,000 ms):
* Increment `search_loops`.
* Call the fast 8B LLM to rewrite/broaden the query (swapping domain synonyms or splitting a multi-hop question into 2–3 sub-queries) and loop back to **Node 3 (Hybrid Search)**.

**Unified fallback when corrective search cannot continue** (also governs the low-confidence path in Node 4):
* **Latency budget exceeded and `retrieved_chunks` is non-empty:** short-circuit to **Answer Generator** with the best available context; the 0.90 citation validator (Node 7) decides whether the answer is supportable.
* **`search_loops >= max_search_loops` with sufficiency status `insufficient`:** route to **"No Supported Answer"**.
* **`retrieved_chunks` is empty:** route to **"No Supported Answer"**.

### Node 6: Single-Step Answer Generator
Instead of a fragile two-step draft-then-cite pipeline, generation and inline citation anchoring happen in **one LLM call** (`nvidia_nim/meta/llama-3.3-70b-instruct`):
* Chunks are presented with short deterministic IDs: `[C1]`, `[C2]`, ..., `[C8]`.
* **Prompt Contract:** Every factual claim must carry an inline marker: `[C1 | "exact short anchor phrase copied verbatim from C1"]`.
* **On Repair Retries (`citation_retries > 0`):** Pass `draft_answer` alongside the structured `citation_errors` list so the model repairs *only* the failing citations rather than rewriting the entire response.

### Node 7: Deterministic Citation Validator (Pure Python, <5 ms)
Zero LLM calls. Runs deterministically after every generation:
1. **Parse:** Regex-extract every `[C<n> | "<anchor_phrase>"]` marker from `draft_answer`.
2. **Verify ID:** Confirm `C<n>` exists in `retrieved_chunks`.
3. **Verify Anchor:** Run `rapidfuzz.fuzz.partial_ratio(normalize(anchor_phrase), normalize(chunk.content)) / 100.0`. Require score `>= 0.90` (configurable in `domain.yaml`).
4. **Emit Verdict:**
   * **Pass:** Record online score `citation_valid_first_pass` (1 if `citation_retries == 0` else 0) and route to **Link Formatter**.
   * **Fail & `citation_retries < 2`:** Increment `citation_retries` and loop back to **Answer Generator**.
   * **Fail & `citation_retries >= 2`:** Apply configured `fallback_mode` (`refuse` -> *"No supported answer"* or `strip_unverified` -> remove unverified sentences with an explicit caveat).

---

## 3. SSE Streaming Contract

Because unverified text must never be displayed as final truth, the FastAPI `/v1/query/stream` endpoint emits structured Server-Sent Events (SSE) for real-time UX while preserving strict verification:

1. `event: stage` — `{"stage": "contextualizing"}` *(turns 2+ only)*
2. `event: stage` — `{"stage": "routing_and_guardrails", "route": "in_domain"}`
3. `event: stage` — `{"stage": "retrieving", "loop": 1, "chunks_found": 8}`
4. `event: stage` — `{"stage": "generating_and_verifying", "attempt": 1}`
5. `event: answer` — Formatted verified Markdown with raw `[C1 | "anchor"]` markers replaced by clickable source links (`doc_id`, `title`, `section_path`, `page_numbers`) and structured citation payloads.
6. `event: done` — `{"trace_id": "...", "latency_ms": 1840, "citations_valid": true}`

---

## 4. HTTP API Contract

Both query endpoints share one request body; `/v1/query/stream` returns the SSE events defined in §3.

```json
{
  "domain_name": "regulatory_accounting",
  "message": "When must an auditor communicate critical audit matters?",
  "conversation_history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "filters": {"jurisdiction": "US"}
}
```

| Endpoint | Method | Response |
| :--- | :--- | :--- |
| `/v1/query` | `POST` | `{"trace_id", "answer", "citations": [{"chunk_id", "doc_id", "title", "section_path", "page_numbers", "anchor_phrase"}], "citations_valid", "refusal_reason", "latency_ms"}` |
| `/v1/query/stream` | `POST` | SSE events per §3 |

`domain_name` selects the active `index_versions` row (resolved once at entry, per §1); `filters` are ANDed with the hardcoded `{"has_injection": {"$eq": false}}` clause. Every endpoint requires `Authorization: Bearer <API_KEY>`.
