# 04. Configuration, Storage Adapters, PostgreSQL Schema & Observability

## 1. Domain Configuration (`configs/<domain>.yaml`)

Everything domain-specific lives in a version-controlled YAML file validated by Pydantic at startup. Every evaluation run records both `version_id` (whose `index_versions` row maps to an Agent Retrieval `collection_id`) and `config_version` (YAML) so config tweaks are always measurable.

```yaml
domain:
  name: "regulatory_accounting"
  config_version: "1.0.0"

backends:
  search: "agent_retrieval"               # agent_retrieval | in_memory (unit tests)
  observability: "postgres"               # postgres | langfuse | both
  decision_model: "jev-latest"

agent_retrieval:
  project_id: "${GCP_PROJECT_ID}"
  location: "us-central1"
  search_mode: "exact_knn"                # exact_knn (<=100k, $0 idle) | ann_index
  ann_min_replicas: 1                     # Override GCP default of 2 when using ann_index
  ann_max_replicas: 1

models:
  contextualizer: "nvidia_nim/meta/llama-3.1-8b-instruct"
  reformulator: "nvidia_nim/meta/llama-3.1-8b-instruct"
  generator: "nvidia_nim/meta/llama-3.3-70b-instruct"
  embedding: "nvidia_nim/nvidia/nv-embedqa-e5-v5"
  embedding_dimensions: 1024
  reranker: "nvidia_nim/nvidia/llama-3_2-nv-rerankqa-1b-v2"

prompts:
  contextualizer: "prompts/contextualizer.j2"
  reformulator: "prompts/reformulator.j2"
  generator: "prompts/generator.j2"

metadata_schema:
  # Custom filterable domain fields added to Agent Retrieval Collection data_schema
  - name: "jurisdiction"
    type: "string"
    filterable: true
  - name: "standard_setter"
    type: "string"
    filterable: true
  - name: "effective_date"
    type: "string"
    filterable: true

ingestion:
  chunking:
    strategy: "structure_aware"           # recursive | structure_aware
    max_tokens: 1000
    min_tokens: 100
    overlap_tokens: 100
  quality_gates:
    max_empty_ratio: 0.15
    max_duplicate_ratio: 0.05
    max_overlong_ratio: 0.35
  injection_scan:
    enabled: true
    threshold: 0.70                       # Noul probability >= 0.70 sets has_injection=true

routing:
  policy: >
    Route queries about financial accounting standards, SEC Staff Accounting Bulletins,
    PCAOB auditing standards, or regulatory compliance guidance to in_domain.
    Route casual greetings to chitchat. Route all unrelated topics to out_of_domain.
  labels: ["in_domain", "out_of_domain", "chitchat"]
  min_confidence: 0.70
  injection_threshold: 0.70

retrieval:
  top_k_initial: 50
  top_k_rerank: 8
  rerank_high_threshold: 0.80             # Bypass System 1 sufficiency grader -> generate
  rerank_low_threshold: 0.25              # Bypass grader -> direct reformulation
  max_search_loops: 2
  latency_budget_ms: 6000

citations:
  similarity_threshold: 0.90
  max_repair_retries: 2
  fallback_mode: "refuse"                 # refuse | strip_unverified
```

---

## 2. Pluggable Adapters

### 2.1 `SearchBackend` Protocol (`src/adapters/search/base.py`)

```python
class SearchBackend(Protocol):
    async def create_index(self, collection_id: str, dimensions: int, custom_fields: list[dict]) -> None: ...
    async def delete_index(self, collection_id: str) -> None: ...
    async def upsert_chunks(self, collection_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    async def search(
        self,
        collection_id: str,
        query: str,
        query_vector: list[float],
        filters: dict[str, Any],
        top_k: int = 50,
    ) -> list[RetrievedChunk]: ...
    async def get_neighbor_chunks(
        self,
        collection_id: str,
        doc_id: str,
        chunk_indices: list[int],
    ) -> list[RetrievedChunk]: ...
```

* **`AgentRetrievalBackend` (Primary — Google Cloud Agent Retrieval / Vector Search 2.0):**
  * Built on the modular `google-cloud-vectorsearch` SDK clients:
    * `VectorSearchServiceClient`: Creates and manages schema-enforced **Collections** (`data_schema` + BYOE `vector_schema`) and optional ScaNN **Indexes**.
    * `DataObjectServiceClient`: Batch-upserts chunks as **Data Objects** (`data_object_id = chunk_id`, full chunk JSON payload in `data`, NVIDIA NIM embeddings in `vectors`).
    * `DataObjectSearchServiceClient`: Executes hybrid/vector search with structured filter operators (`$and`, `$eq`, `$in`), hardcoding `{"has_injection": {"$eq": False}}` on every retrieval call.
  * **SDK verification:** These three client classes are confirmed against `google-cloud-vectorsearch` (`google.cloud.vectorsearch_v1`, 0.11.x), and the `gcloud vector-search collections indexes delete ...` CLI form matches the `vectorsearch/v1` surface.
  * **Collection `data_schema` (no `additionalProperties`):** Agent Retrieval rejects `additionalProperties: true`, so the schema is generated at `create_index()` time by merging the fixed core chunk fields with the filterable `metadata_schema` fields from `domain.yaml`. `Chunk.custom_metadata` keys must be declared in `metadata_schema`; they are flattened to the top level of `data` at upsert, and undeclared keys are rejected at ingest.

    ```json
    {
      "type": "object",
      "properties": {
        "chunk_id":        {"type": "string"},
        "doc_id":          {"type": "string"},
        "title":           {"type": "string"},
        "chunk_index":     {"type": "integer"},
        "section_path":    {"type": "array", "items": {"type": "string"}},
        "page_numbers":    {"type": "array", "items": {"type": "integer"}},
        "content":         {"type": "string"},
        "has_injection":   {"type": "boolean"},
        "injection_score": {"type": "number"},
        "jurisdiction":    {"type": "string"},
        "standard_setter": {"type": "string"},
        "effective_date":  {"type": "string"}
      }
    }
    ```

    The last three fields are merged in from the reference `metadata_schema` in §1. The BYOE `vector_schema` declares one dense vector field (`dimensions: 1024`, `distance_metric: cosine`) populated from `nvidia/nv-embedqa-e5-v5`.
  * **Direct Neighbor Expansion:** Fulfills `get_neighbor_chunks()` directly against the Collection via a metadata query (`doc_id == X AND chunk_index IN [...] AND has_injection == False`)—no Postgres round-trip needed.
  * **Cost Control (Zero Idle Serving Cost):**
    * Uses **Exact KNN** by default (`search_mode: "exact_knn"`) for corpora up to 100,000 Data Objects (**0 provisioned Capacity Units**; storage + usage-based reads only).
    * When an ANN Index is created for low-latency benchmarking or >100k scale, explicitly sets `min_replica_count=1, max_replica_count=1` and can be torn down without touching the Collection:
      ```bash
      gcloud vector-search collections indexes delete <INDEX_ID> \
        --collection=<COLLECTION_ID> --location=<REGION> --project=<PROJECT_ID>
      ```
  * **Cleanup Gotcha:** Agent Retrieval requires a Collection to be empty before `delete_collection()` succeeds. `delete_index()` must batch-delete Data Objects (and any attached ANN Index) before deleting the Collection itself.
* **`InMemorySearchBackend` (Unit Tests Only):**
  * Lightweight in-memory cosine + keyword filter mock implementing the exact same `SearchBackend` protocol so unit tests and fast PR checks run with zero cloud credentials.

### 2.2 `DecisionClient` Protocol (`src/adapters/decision/base.py`)

```python
class DecisionClient(Protocol):
    async def evaluate(
        self,
        state: str | dict[str, Any],
        questions: dict[str, DecisionQuestion],  # Choice | Noul | Score
    ) -> DecisionResult: ...
```

* **`JevClient` (v1 Default):** Uses `langchain-typesafe>=0.1.0` (`TypeSafeClassifier`) or direct async HTTP calls to `https://api.typesafe.ai/v1/systemone` (`model="jev-latest"`). Supports `TYPESAFE_BASE_URL` for private gateways.
* **Data Residency Escape Hatch:** Because nodes depend only on `DecisionClient`, regulated deployments that prohibit third-party APIs can swap in an in-region self-hosted System 1 adapter (e.g., Stanford/NVIDIA CLM-8B on vLLM) without touching LangGraph code.

---

## 3. PostgreSQL Schema (conceptual reference; Alembic revision `0001_initial.py`)

The DDL below is the conceptual schema. It ships as Alembic revision `alembic/versions/0001_initial.py` and is applied with `alembic upgrade head`.

Because Agent Retrieval stores all chunks, payloads, and embeddings inside managed Collections, PostgreSQL requires **no `pgvector` extension and no `chunks` table**—it serves purely as the relational control plane for versioned Collection pointers, offline golden-set evals, and optional OTEL observability:

```sql
-- 1. Versioned Collection Registry (maps each release to an Agent Retrieval Collection)
CREATE TABLE index_versions (
    version_id      UUID PRIMARY KEY,
    domain_name     TEXT NOT NULL,
    collection_id   TEXT NOT NULL UNIQUE,   -- Agent Retrieval Collection ID
    ann_index_id    TEXT,                   -- NULL when using Exact KNN (<=100k)
    config_version  TEXT NOT NULL,
    chunking_config JSONB NOT NULL,
    quality_report  JSONB NOT NULL DEFAULT '{}',
    status          TEXT NOT NULL,          -- building | gated_failed | active | archived
    is_active       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Guarantee at most one active Collection per domain
CREATE UNIQUE INDEX uq_active_index_per_domain
    ON index_versions (domain_name) WHERE is_active = TRUE;

-- 2. Offline Golden-Set Evaluation Runs
CREATE TABLE eval_runs (
    run_id              UUID PRIMARY KEY,
    version_id          UUID NOT NULL REFERENCES index_versions(version_id),
    config_version      TEXT NOT NULL,
    precision_at_k      FLOAT NOT NULL,
    recall_at_k         FLOAT NOT NULL,
    f1_at_k             FLOAT NOT NULL,
    pre_rerank_recall   FLOAT NOT NULL,
    router_f1           FLOAT,
    citation_valid_rate FLOAT,
    p50_latency_ms      INT,
    p95_latency_ms      INT,
    cost_per_1k_usd     FLOAT,
    passed_gate         BOOLEAN NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE eval_results (
    result_id       UUID PRIMARY KEY,
    run_id          UUID NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    query_id        TEXT NOT NULL,
    precision_at_k  FLOAT NOT NULL,
    recall_at_k     FLOAT NOT NULL,
    f1_at_k         FLOAT NOT NULL,
    citation_valid  BOOLEAN,
    latency_ms      INT,
    failure_bucket  TEXT,                   -- retrieval_miss | reranker_drop | boundary_split | etc.
    details         JSONB NOT NULL DEFAULT '{}'
);

-- 3. OpenTelemetry Spans & Online Scores (observability = postgres | both)
CREATE TABLE otel_spans (
    trace_id        TEXT NOT NULL,
    span_id         TEXT PRIMARY KEY,
    parent_span_id  TEXT,
    name            TEXT NOT NULL,
    start_time      TIMESTAMPTZ NOT NULL,
    end_time        TIMESTAMPTZ NOT NULL,
    status_code     TEXT NOT NULL DEFAULT 'OK',
    attributes      JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX idx_otel_spans_trace_id ON otel_spans (trace_id, start_time);

CREATE TABLE trace_scores (
    score_id        UUID PRIMARY KEY,
    trace_id        TEXT NOT NULL,
    name            TEXT NOT NULL,          -- citation_valid_first_pass, retrieval_loops, etc.
    value           FLOAT NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

---

## 4. OpenTelemetry-Native Observability & `ScoreSink`

### Instrument Once, Swap Exporters via Config
Every ingestion stage and LangGraph node emits standard OpenTelemetry spans—never vendor-specific SDK calls inside business logic:

* **Span Attributes Captured:** `model_name`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `index_version_id`, `collection_id`, `config_version`, `jev.domain_route`, `jev.route_confidence`, `jev.is_injection_prob`, `jev.sufficiency_choice`, `rerank.top1_score`, `search_loops`, `citation_retries`.
* **Exporter Routing (`backends.observability`):**
  * **`postgres`:** Registers a custom async `BatchSpanProcessor` + `PostgresSpanExporter` writing directly to `otel_spans`. Zero external SaaS dependencies; full in-region compliance.
  * **`langfuse`:** Exports spans via OTLP directly to Langfuse Cloud or self-hosted Langfuse (Langfuse v3+ is natively OTEL-backed), giving developers rich nested trace timelines and prompt/dataset UIs.
  * **`both`:** Registers both span processors simultaneously—PostgreSQL for compliance retention, Langfuse for visual debugging.

### Unified `ScoreSink` Protocol
A thin `ScoreSink.record_score(trace_id, name, value, metadata)` interface pairs with the OTEL tracer:
* **Online Deterministic Scores (every live query):** `citation_valid_first_pass` (0/1), `citation_retries` (int), `retrieval_loops` (int), `needs_retrieval` (0/1).
* **Offline Eval Scores (every release gate):** Aggregate and per-query `Precision@k`, `Recall@k`, `F1@k` logged to `eval_runs`/`eval_results` in Postgres mode, or mapped to Langfuse Datasets & Experiments in Langfuse mode.

---

## 5. Index Admin API & Environment Contract

### 5.1 Admin Routes

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/v1/ingest` | `POST` | Multipart upload or `source_uri` list -> runs the gated ingestion pipeline; returns `version_id`, `status` (`building` / `gated_failed`), and `quality_report` |
| `/v1/indexes` | `GET` | Lists `index_versions` for a domain (`version_id`, `collection_id`, `status`, `is_active`, `created_at`) |
| `/v1/indexes/{version_id}/promote` | `POST` | Atomically flips `is_active` to this version (only after the eval gate passes) |
| `/v1/indexes/{version_id}/rollback` | `POST` | Atomically flips `is_active` back to this version |

### 5.2 Environment Variables

| Variable | Required | Purpose |
| :--- | :--- | :--- |
| `DATABASE_URL` | Yes | PostgreSQL DSN |
| `GCP_PROJECT_ID` | Yes | Agent Retrieval project |
| `GOOGLE_APPLICATION_CREDENTIALS` | Yes (or ADC) | GCP service-account key |
| `NVIDIA_NIM_API_KEY` | Yes | LiteLLM -> NVIDIA NIM chat, embeddings, rerank |
| `TYPESAFE_API_KEY` | Yes | Jev System 1 calls |
| `TYPESAFE_BASE_URL` | No | Private/self-hosted System 1 gateway |
| `API_KEY` | Yes | Bearer token required by every API endpoint |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | No | Required only when `backends.observability` includes `langfuse` |
