# 01. Architecture & System Overview: Governed, Cited RAG Platform

## 1. Vision & Positioning

This project is a **developer-first, domain-agnostic document ingestion and cited Q&A platform** designed for high-trust, regulated environments (accounting, audit, banking, insurance, legal, and compliance). Rather than treating RAG as a single-shot prompt over a vector store, the platform treats **content operations, calibrated routing, deterministic verification, and continuous evaluation** as first-class engineering systems.

### Core Design Principle: Three-Tier Intelligence

Instead of throwing a large generative LLM at every decision in the pipeline—which inflates p95 latency, burns token budgets, and introduces uncalibrated structured-output drift—intelligence is strictly partitioned into three tiers:

| Tier | Technology | Role in Platform | Why It Belongs Here |
| :--- | :--- | :--- | :--- |
| **System 1 (Decision Models)** | **TypeSafe AI Jev** (`jev-latest`) behind a pluggable `DecisionClient` | Prompt-injection scanning, domain routing, `needs_retrieval` gating, and retrieval sufficiency grading | Non-autoregressive parallel forward pass (~70–500 ms, ~$0.042/1M input tokens, output free); returns typed `Choice`, `Noul`, and `Score` outputs with calibrated probabilities and 0% schema errors. |
| **System 2 (Generative LLMs)** | **LiteLLM + NVIDIA NIM** (`nvidia_nim/`) | Query contextualization (turns 2+ only), query reformulation (on retrieval miss), and answer synthesis / citation repair | Reserved exclusively for tasks that require open-ended language understanding or prose synthesis. |
| **Deterministic Code** | **Python + PostgreSQL** | Structural parsing, chunking, hard token caps, `rapidfuzz` >= 0.90 citation verification, ingestion quality gates, and anchor-based `Precision@k` / `Recall@k` / `F1@k` release gates | Fast (<5 ms), 100% reproducible, auditable, and immune to LLM hallucination. |

---

## 2. End-to-End Pipelines

### 2.1 Ingestion & Release-Gate Pipeline

```mermaid
flowchart LR
  A[Docs: PDF, DOCX, HTML, MD] --> B[Format Parser Registry]
  B --> C[ParsedDocument IR: blocks, section_path, page, char_spans]
  C --> D[Chunker Registry: recursive / structure_aware]
  D --> E[Hard Token Cap Post-Processor]
  E --> F[System 1 Injection Scan: Noul -> has_injection, injection_score]
  F --> G[Quality Gates: empty <= 15%, dup <= 5%, overlong <= 35%]
  G --> H[LiteLLM Embeddings -> Upsert Data Objects to versioned Agent Retrieval Collection]
  H --> I[Golden-Set Eval Harness: Precision@k, Recall@k, F1@k]
  I -- pass --> J[Atomic Promote active version_id in Postgres]
  I -- fail --> K[Block Release & Log Regressions]
```

### 2.2 Query Pipeline (LangGraph)

```mermaid
flowchart LR
  Q[User Message + History] --> C{Turn > 1?}
  C -- yes --> CTX[Query Contextualizer: 8B LLM]
  C -- no --> G1
  CTX --> G1[System 1 Front-Door Gate: Jev parallel call<br/>is_injection + domain_route + needs_retrieval]
  G1 -- injection / out_of_domain --> REJ[Configurable Refusal]
  G1 -- needs_retrieval=false --> GEN
  G1 -- in_domain --> RET[Agent Retrieval Search: has_injection=false<br/>+ LiteLLM Rerank]
  RET --> FAST{Top-1 Rerank Score<br/>in Ambiguous Band?}
  FAST -- high --> GEN
  FAST -- low --> REF[Query Reformulator LLM]
  FAST -- ambiguous --> S1[System 1 Sufficiency Grader:<br/>Choice: sufficient / needs_expansion / insufficient]
  S1 -- sufficient --> GEN[Answer Generator LLM]
  S1 -- needs_expansion --> EXP[Fetch Neighbor Data Objects:<br/>chunk_index -1 / +1] --> GEN
  S1 -- insufficient & retries < 2 --> REF --> RET
  S1 -- retries >= 2 --> NOSUP[No Supported Answer]
  GEN --> VAL[Deterministic Citation Validator:<br/>rapidfuzz >= 0.90]
  VAL -- pass --> FMT[Link Formatter -> SSE Stream]
  VAL -- fail & retries < 2 --> GEN
  VAL -- fail & retries >= 2 --> NOSUP
```

---

## 3. Pluggable Core Interfaces (v1 Scope)

To avoid "adapter soup" while maintaining clean extensibility and fast unit testing, v1 implements narrow Python `Protocol` interfaces:

| Layer | Protocol / Abstraction | v1 Implementations |
| :--- | :--- | :--- |
| **Document Parsing** | `DocumentParser.parse(bytes, meta) -> ParsedDocument` | `PyMuPDF4LLM` (PDF, or IBM `Docling` for MIT), `python-docx` (DOCX), `trafilatura` + `BS4` (HTML), `markdown-it-py` (MD) |
| **Chunking** | `Chunker.chunk(doc, config) -> list[Chunk]` | `recursive` (baseline), `structure_aware` (section-path breadcrumbs) |
| **Search Backend** | `SearchBackend` (`create_index`, `upsert_chunks`, `search`, `get_neighbor_chunks`) | **`agent_retrieval`** (Google Cloud Agent Retrieval / Vector Search 2.0 — primary, with BYOE + unified JSON payload storage), **`in_memory`** (lightweight local mock strictly for fast unit tests) |
| **System 1 Decisions** | `DecisionClient.evaluate(state, questions) -> DecisionResult` | `JevClient` (`jev-latest` via `langchain-typesafe` / HTTP API), extensible to self-hosted in-region models (e.g., CLM-8B) |
| **System 2 & Rerank** | Unified LiteLLM client | NVIDIA NIM (`nvidia_nim/` for chat, embeddings, and `litellm.rerank`) |
| **Observability & Evals** | OpenTelemetry `SpanExporter` + `ScoreSink` | `postgres` (local / strict in-region audit), `langfuse` (OTLP + Datasets/Scores), or `both` |

---

## 4. Key Engineering Trade-Offs & Guardrails

1. **Latency & Cost Control (1 LLM Call on the Happy Path):**
   A naive corrective-RAG graph can fire 6–8 sequential LLM calls per question. By skipping contextualization on turn 1, batching front-door checks into a single parallel Jev call, using rerank-score fast paths to bypass sufficiency grading on obvious hits/misses, and running deterministic citation verification in Python, a standard turn-1 in-domain query executes **1 single generative LLM call**.
2. **Zero Idle Serving Cost on Search:**
   Using **Google Cloud Agent Retrieval (Vector Search 2.0)** with **Exact KNN** for corpora up to 100,000 chunks requires **0 provisioned Capacity Units** (storage + per-query reads only). When an optional ScaNN ANN Index is created for low-latency benchmarking or >100k scale, deleting the Index stops hourly CU billing immediately while leaving the Collection and Data Objects intact.
3. **Slimmer PostgreSQL Footprint:**
   Because Agent Retrieval stores both BYOE embeddings and full chunk JSON payloads inside a schema-enforced Collection, PostgreSQL does not need `pgvector` or a mirrored `chunks` table—it handles only relational state (`index_versions`, `eval_runs`/`eval_results`, and optional `otel_spans`/`trace_scores`).
4. **Hard Execution Budgets:**
   Every request tracks `start_time_ms`, `search_loops` (max 2), and `citation_retries` (max 2). If elapsed time exceeds `latency_budget_ms` (default 6,000 ms) and at least one chunk has been retrieved, corrective search stops and the request short-circuits to generation with the best available context—the deterministic 0.90 citation validator still decides whether the answer is supportable. `No Supported Answer` is returned only when no chunks were retrieved or the loop cap is hit with an `insufficient` grading.
5. **Zero Vendor Lock-In for Observability & Data Residency:**
   All nodes emit standard OpenTelemetry (OTEL) spans. Regulated deployments can keep 100% of traces and eval scores inside PostgreSQL; developer teams can flip one config flag to export to Langfuse (or fan out to both simultaneously).
6. **Anchor-Based Evals Immune to Re-Chunking:**
   Golden evaluation queries are labeled against `(doc_id, section_path / page / char_span)` rather than `chunk_id`, enabling true apples-to-apples comparisons when switching chunkers or index versions.

---

## 5. Target Repository Layout

```text
governed-rag/
├── configs/
│   └── regulatory_accounting.yaml    # Reference domain config (PCAOB / SEC public corpus)
├── prompts/
│   ├── contextualizer.j2
│   ├── reformulator.j2
│   └── generator.j2
├── src/
│   ├── api/                          # FastAPI app + SSE streaming endpoints + index admin routes
│   ├── config/                       # Pydantic config models & YAML loader
│   ├── ingestion/
│   │   ├── ir.py                     # ParsedDocument, Block, Chunk Pydantic schemas
│   │   ├── parsers/                  # pdf.py, docx.py, html.py, markdown.py + registry
│   │   ├── chunkers/                 # recursive.py, structure_aware.py + token_capper.py
│   │   ├── gates.py                  # Empty/dup/overlong gates + System 1 injection scan
│   │   └── pipeline.py               # Async ingestion orchestrator & versioned promotion
│   ├── query/
│   │   ├── state.py                  # LangGraph TypedDict state
│   │   ├── nodes/                    # contextualizer, s1_gate, retrieve, s1_grader, generate, validate
│   │   └── graph.py                  # Compiled LangGraph StateGraph
│   ├── adapters/
│   │   ├── search/                   # base.py (Protocol), agent_retrieval.py, in_memory.py
│   │   ├── decision/                 # base.py (Protocol), jev.py
│   │   ├── llm/                      # litellm_client.py (NVIDIA NIM chat, embed, rerank)
│   │   └── observability/            # otel.py, postgres_exporter.py, langfuse_exporter.py, scores.py
│   └── evals/
│       ├── golden_set.jsonl          # Frozen public-corpus queries + stable anchors
│       ├── baseline.json             # Committed CI baseline (F1@8, citation validity, p95, config_version)
│       ├── harness.py                # Computes P@k, R@k, F1@k, citation validity, p50/p95 latency
│       └── error_taxonomy.py         # Automated failure-mode bucketing
├── alembic/versions/                 # 0001_initial.py: state, evals, OTEL (alembic.ini at repo root)
├── .github/workflows/eval-gate.yml   # PR CI workflow failing on F1 / citation regression
├── .env.example                      # DATABASE_URL (existing Postgres) + provider keys; copy to .env
└── Makefile                          # make dev, make ingest, make eval, make test
```

---

## Document Series Index

* **01-architecture-and-overview.md** *(this document)* — Vision, three-tier intelligence, system flows, trade-offs, and repo structure.
* **02-ingestion-parsing-and-chunking.md** — Format parsers, `ParsedDocument` IR, pluggable chunkers, System 1 injection scanning, quality gates, and versioned Collection lifecycle.
* **03-query-pipeline-and-citations.md** — LangGraph state machine, conversational contextualization, System 1 routing and sufficiency grading, corrective search, single-step generation + 0.90 citation validation loop, and SSE streaming.
* **04-storage-config-and-observability.md** — `domain.yaml` specification, Agent Retrieval (`SearchBackend`) and `DecisionClient` protocols, slimmed PostgreSQL DDL, and OTEL-native observability (Postgres / Langfuse).
* **05-evals-security-and-roadmap.md** — Anchor-based golden-set evals, public corpus strategy, CI/CD regression gating, threat model, benchmark ablation plan, and build roadmap.
