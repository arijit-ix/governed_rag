# Governed RAG

A developer-first, domain-agnostic document ingestion and cited Q&A platform for high-trust,
regulated environments. The design keeps intelligence in three tiers: System 1 decision models
(TypeSafe AI Jev), System 2 generative LLMs (LiteLLM + NVIDIA NIM), and deterministic Python
(parsing, chunking, quality gates, citation verification, evals).

The full design lives in [`specs/`](specs/):

| Document | Contents |
| :--- | :--- |
| [01](specs/01-architecture-and-overview.md) | Vision, three-tier intelligence, pipelines, trade-offs, layout |
| [02](specs/02-ingestion-parsing-and-chunking.md) | Parsers, `ParsedDocument` IR, chunkers, injection scan, quality gates |
| [03](specs/03-query-pipeline-and-citations.md) | LangGraph pipeline, System 1 routing, citation loop, SSE, API contract |
| [04](specs/04-storage-config-and-observability.md) | `domain.yaml`, adapters, PostgreSQL schema, OTEL, admin API |
| [05](specs/05-evals-security-and-roadmap.md) | Golden-set evals, threat model, ablations, roadmap |

## Status

Phase 1 (gated ingestion + cited query pipeline), Phase 2 (observability, evals, CI gate,
optional ANN helpers), and the Phase 3 multi-tenant isolation slice are implemented:

- **Ingestion** (`src/ingestion/`): PDF / DOCX / HTML / Markdown parsers to `ParsedDocument`,
  structure-aware and recursive chunkers with token caps and overlap, quality gates (empty,
  exact/near-duplicate, overlong), Noul injection scanning and quarantine, batch embeddings, and
  collection indexing through the `SearchBackend` protocol.
- **Versioned registry** (`src/registry.py`): PostgreSQL-backed `index_versions` with candidate
  `building` / `gated_failed` / `active` / `archived` states, promotion, rollback, and the
  optional `ann_index_id` pointer.
- **Query pipeline** (`src/query/`): LangGraph graph — turn-2+ contextualizer, parallel System 1
  injection/route/`needs_retrieval` gate, retrieval + rerank, sufficiency grader, neighbor
  expansion, reformulation loop capped by `max_search_loops`, latency-budget fallback, generator,
  citation anchor verification with repair retries and deterministic refusal, formatted answer
  with source links, and online trace scores.
- **API** (`src/api/`): Bearer-authenticated `POST /v1/query`, `POST /v1/query/stream` (SSE),
  `POST /v1/ingest`, `GET /v1/indexes`, `POST /v1/indexes/{version_id}/promote|rollback`, plus
  unauthenticated `GET /healthz`.
- **Observability** (`src/adapters/observability/`): OpenTelemetry spans for ingestion and query
  nodes, swappable `postgres` / `langfuse` / `both` exporters, `PostgresSpanExporter` writing
  `otel_spans`, and deterministic online `ScoreSink`s writing `trace_scores` and/or Langfuse.
- **Evals** (`src/evals/`): 73-query anchor-based golden set, offline deterministic harness
  (`--mode offline`, CI-safe) and live harness (`--mode live`), failure-mode taxonomy, and a
  committed `baseline.json` gate (`F1@8` drop ≤ 0.02, citation validity ≥ 0.95, zero injection
  leaks) wired into `.github/workflows/eval-gate.yml`.
- **Optional ANN** (`src/adapters/search/ann.py`): `make ann-up` / `make ann-down` provision and
  tear down a single-replica ScaNN Index for latency benchmarking while leaving the Collection
  and Data Objects intact.
- **Multi-tenancy** (`src/tenancy.py`, migration `0002_tenant_isolation`): every index version,
  Collection, chunk, span, and score carries a `tenant_id`. See "Multi-tenancy" below.
- **Temporal queries** (`src/temporal.py`): chunks carry `[effective_from, effective_until)`
  validity windows; `as_of` pins a query to the standards effective on that date.
- **Self-hosted System 1** (`src/adapters/decision/self_hosted.py`): in-region
  `DecisionClient` over an OpenAI-compatible local endpoint; switch with
  `backends.decision_backend: self_hosted`. See "Self-hosted DecisionClient" below.
- **Control Room UI** (`frontend/`): React + Vite + TypeScript chat-and-citations console served
  by FastAPI at `/ui` when `frontend/dist` exists. Talks only to the live API. See
  "Front-end: Control Room" below.
- **Offline test suite**: parsers, chunkers, gates, registry, Agent Retrieval helpers, ANN
  helpers, ingestion pipeline, citation validation, graph scenarios, observability exporters and
  sinks, eval harness/metrics/gate, tenant isolation, and end-to-end API flows.

## Working offline (contributors)

Developing or fixing code needs **no keys, cloud, or database**: the unit suite and the
offline eval gate run entirely on fakes/in-memory backends. Install once
(`pip install -e ".[dev]"`, Python ≥3.11, from the repo root), then verify with
`python -m pytest -q` and the offline harness command under
[Evaluations](#evaluations). Humans: start with [`CONTRIBUTING.md`](CONTRIBUTING.md).
Coding agents: start with [`AGENTS.md`](AGENTS.md) — architecture invariants, the
offline-first setup, a where-to-change-what map, and hard rules (tenant-from-credential,
deterministic citation refusal, baseline discipline). The live Quickstart below is only
needed to run real queries.

## Quickstart

Run from the repository root so `configs/` and `prompts/` resolve.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env          # set DATABASE_URL to your Postgres server + real provider keys

# Make sure the database named in DATABASE_URL exists, then apply migrations:
python -m alembic upgrade head

python -m uvicorn src.api.main:app --reload --port 8000
# open http://localhost:8000/healthz and /docs
# (with a built UI in frontend/dist, http://localhost:8000/ui serves the Control Room)
```

Ingest documents and activate an index version. Either use the CLI (prints the ingestion
result JSON; `--promote` activates the new version only when all quality gates pass):

```bash
python -m src.ingestion.pipeline --promote path/to/docs
```

or go through the authenticated admin API:

```bash
export API_KEY=dev-key   # matches .env

# Upload files (multipart; repeat `files` for several files) plus shared metadata
curl -X POST http://localhost:8000/v1/ingest \
  -H "Authorization: Bearer $API_KEY" \
  -F "files=@path/to/as3101.pdf" \
  -F 'metadata={"title": "PCAOB AS 3101", "custom_metadata": {"jurisdiction": "US"}}'

# Or ingest server-local paths
curl -X POST http://localhost:8000/v1/ingest \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"source_uris": ["data/as3101.pdf"], "metadata": {"title": "PCAOB AS 3101"}}'

curl -X POST http://localhost:8000/v1/indexes/<version_id>/promote \
  -H "Authorization: Bearer $API_KEY"

curl -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"domain_name": "regulatory_accounting", "message": "When must critical audit matters be communicated?"}'
```

A query before any version is promoted returns `404`; use `GET /v1/indexes?domain_name=...` to
list versions and `POST /v1/indexes/{version_id}/rollback` to restore an earlier active version.
Use `POST /v1/query/stream` for the same query body as SSE (`stage`, `answer`, `done` events).

Point `DATABASE_URL` in `.env` at an existing PostgreSQL server (the API, Alembic, and CLIs
load `.env` automatically; real environment variables take precedence). No Postgres container is
shipped — create the database yourself (e.g. `createdb governed_rag`) and run the Alembic
migration against it.

`make` targets are available for Unix/make users (`make help`): `install`, `dev`, `test`,
`lint`, `migrate`, `ingest`, `eval`, `eval-live`, `eval-baseline`, `ann-up`, `ann-down`,
`ui-install`, `ui-dev`, `ui-build`, `ui-test`, `ui-typecheck`.

## Evaluations

The golden set (`src/evals/golden_set.jsonl`, 73 queries) is balanced per `specs/05` §1.3:
in-domain single-hop and cross-section queries, multi-turn follow-ups, out-of-domain and
unanswerable cases, direct/indirect prompt-injection attacks, and temporal `as_of` cases.

```bash
# CI-safe deterministic run: in-memory corpus + fake LLM/decision/reranker
python -m src.evals.harness --mode offline \
  --config configs/regulatory_accounting.yaml \
  --golden-set src/evals/golden_set.jsonl \
  --baseline src/evals/baseline.json \
  --corpus data/corpus \
  --json-out eval-report.json

# Re-measure the committed baseline (deliberate release action)
make eval-baseline

# Live run against the active Agent Retrieval version (or pass --version-id)
make eval-live
```

The harness fails (exit code `1`) when `F1@8` drops by more than `0.02` versus the committed
baseline, citation validity falls below `0.95`, or any injection case leaks. The offline mode is
deterministic and requires no GCP, NVIDIA NIM, or database credentials, so the same gate runs on
every PR in `.github/workflows/eval-gate.yml`.

### Ablation table

Measurements below are from the committed offline reference run
(`src/evals/baseline.json`, `corpus=pcaob_sec_public`, `mode=offline`, `config_version=1.0.0`).
The offline fixtures exercise the full graph deterministically, so only the complete
configuration is measured; the intermediate rows require the live NVIDIA NIM reranker and are
deliberately left unmeasured rather than estimated.

| Configuration | Precision@8 | Recall@8 | F1@8 | Citation Validity % | p50 / p95 Latency | $/1k Queries |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline:** `recursive` + vector-only + single-shot LLM | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| **2. + Hybrid & Rerank:** hybrid search + NVIDIA NIM reranker | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| **3. + Structure-Aware:** `structure_aware` chunking + breadcrumbs | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| **4. + Full System 1 & Corrective Loop:** offline reference run | 0.1450 | 1.0000 | 0.2507 | 100.0 | 83 / 100 ms | $1.31 |

Low Precision@8/F1@8 is expected here: most golden queries have a single expected anchor, so a
correct top-1 hit still scores `1/8` precision by construction. Recall@8 and citation validity
are the primary retrieval/grounding signals.

## Observability

Spans and online scores are wired through `backends.observability` in the domain config:

- `postgres` (default): `PostgresSpanExporter` writes `otel_spans`; `PostgresScoreSink` writes
  `trace_scores`.
- `langfuse`: OTLP span export plus `LangfuseScoreSink` (requires `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY`, optional `LANGFUSE_HOST`).
- `both`: fan out to both sinks.

Every live query emits exactly four online scores: `citation_valid_first_pass`,
`citation_retries`, `retrieval_loops`, and `needs_retrieval`. The API trace id is propagated into
the OTel root span so `otel_spans.trace_id` matches `trace_scores.trace_id` and SSE `done` events.
Tracing is configured lazily in the app lifespan; unit tests inject `configure_observability=False`
(or explicit fakes) and stay fully offline. Spans and scores are tenant-tagged (`tenant_id`
column + attributes) so traces can be partitioned per tenant.

## Multi-tenancy

Tenant identity is derived from the credential, never from the request body:

- `TENANT_API_KEYS_JSON={"acme":"...","globex":"..."}` binds each API key to its tenant.
- The legacy `API_KEY` stays bound to the `default` tenant, or to the `X-Tenant-ID` header when
  sent. Existing single-tenant deployments need no change.

Isolation is enforced at four layers:

1. **Registry** — `index_versions.tenant_id` with one active version per (tenant, domain);
   promotion/rollback/listing are tenant-scoped.
2. **Collections** — each tenant ingests into its own Agent Retrieval Collection
   (`col-<tenant>-<domain>-<version-prefix>`); CLI: `python -m src.ingestion.pipeline --tenant-id acme ...`.
3. **Chunks (document-level entitlements)** — every chunk is stamped with its `tenant_id` core
   field; search and neighbor queries hardcode `tenant_id == <authenticated tenant>` alongside
   `has_injection == false`, and caller-supplied tenant filters are discarded. A source document
   declaring a different tenant is rejected at ingest.
4. **Traces** — `otel_spans`/`trace_scores` rows and span attributes carry `tenant_id`.

A request body or ingest metadata that declares a tenant other than the authenticated one is
rejected with `403`; cross-tenant index ids are reported as unknown (`404`). Apply the migration
with `python -m alembic upgrade head` (existing rows land in the `default` tenant).

## Temporal ("as of") queries

Standards are versioned documents: each ingested document carries a validity window
`[effective_from, effective_until)` stamped onto its chunks as core fields (ISO dates; empty =
open-ended). Set them via document metadata — `effective_from`/`effective_until`, or the legacy
domain field `effective_date` as an alias for `effective_from`:

```bash
curl -X POST http://localhost:8000/v1/ingest ... \
  -F 'metadata={"custom_metadata": {"effective_date": "2020-01-01"}, "effective_until": "2025-01-01"}'
```

Query with `"as_of": "2024-06-01"` and only chunks effective on that date are eligible —
superseded standards cannot answer historical questions and future standards cannot answer
current ones; if nothing was effective yet, the answer is the deterministic
`"No supported answer."` refusal. Invalid dates are rejected (`400` on query, gated-failed on
ingest). Omitting `as_of` keeps the legacy unpinned behavior. Citation payloads and the Sources
section report each chunk's validity window, and spans/scores carry the `as_of` pin. Two golden
queries (`q-072`/`q-073`) cover the pinned and pre-effective cases in the CI gate.

## Self-hosted DecisionClient

System 1 routing can run fully in-region with no external API by pointing
`backends.decision_backend` at `self_hosted`:

```yaml
backends:
  decision_backend: "self_hosted"        # jev (default) | self_hosted
  decision_model: "clm-8b"               # served model name
  self_hosted_decision_base_url: "http://localhost:8000"   # or $SELF_HOSTED_DECISION_BASE_URL
```

The adapter calls any OpenAI-compatible chat-completions endpoint (vLLM, TGI, SGLang, Ollama),
sends all questions in one deterministic prompt (temperature 0), and normalizes the JSON answer
into the same `QuestionResult` contract as the Jev client — choice labels/probabilities, noul
probabilities, and clamped scores. No API key is sent unless `SELF_HOSTED_DECISION_API_KEY` is
set. Servers that natively return the System 1 `{"results": {...}}` shape are also accepted.
The factory (`build_decision_client`) is used by the API, ingestion CLI, and live eval harness,
so switching backends is a config-only change.

## Optional ANN index

Exact KNN is the default and costs zero provisioned serving units. For latency benchmarking or
corpora above ~100k chunks, provision a single-replica ScaNN Index on the active version:

```bash
make ann-up      # create the Index, record ann_index_id on index_versions
make ann-down    # delete only the Index; Collection + Data Objects stay intact
```

Then set `backends.agent_retrieval.search_mode: ann_index` in the domain config.

## Layout

```text
configs/regulatory_accounting.yaml   Reference domain config (PCAOB / SEC public corpus)
prompts/                             contextualizer.j2, reformulator.j2, generator.j2
src/api/                             FastAPI app, SSE query routes, index admin routes
src/config/                          Pydantic config models + YAML loader
src/ingestion/                       IR, parser/chunker registries, gates, pipeline (Phase 1)
src/query/                           LangGraph state, nodes, compiled graph (Phase 1)
src/adapters/search/                 SearchBackend protocol, Agent Retrieval, in-memory
src/adapters/decision/               DecisionClient protocol, Jev client
src/adapters/llm/                    LiteLLM wrapper (NVIDIA NIM chat, embed, rerank)
src/adapters/observability/          OTEL setup, ScoreSink, Postgres/Langfuse exporters
src/evals/                           Golden set, baseline, harness, error taxonomy
src/tenancy.py                       Tenant id normalization + default tenant
frontend/                            React/Vite/TS Control Room UI (chat + citations; built to dist/)
alembic/versions/0001_initial.py     index_versions, eval_runs, eval_results, otel_spans, trace_scores
alembic/versions/0002_tenant_isolation.py  tenant_id on versions/spans/scores/eval runs
.env.example                         DATABASE_URL (existing Postgres) + provider keys
```

## Configuration

All domain behaviour is driven by `configs/regulatory_accounting.yaml`, validated at startup by
`src/config/models.py`. `${ENV_VAR}` placeholders are expanded by `src/config/loader.py`. See
`specs/04` §1 for the full reference.

Required environment variables are documented in `.env.example` and `specs/04` §5.2. Copy
`.env.example` to `.env` and set `DATABASE_URL` to your running PostgreSQL server; `src/config/env.py`
loads it for the API, Alembic, and CLIs without overriding variables already set in the shell.

## Front-end: Control Room

`frontend/` is a React 19 + Vite + TypeScript app ("Governed RAG · Control Room") that renders the
live query pipeline as a signal chain — Contextualize → Route & guard → Retrieve & grade → Generate
→ Validate → Finalize — with the answer sheet appearing only after citation verification passes.
It is **chat + citations only** (no index admin or ingestion UI), and it talks **only to the live
API** (no mock/offline runtime): every run needs `GCP_*`, `NVIDIA_NIM_API_KEY`, and
`TYPESAFE_API_KEY` (or a `self_hosted` decision backend), a running Postgres, and an ingested and
promoted active index version.

FastAPI serves the built app at `/ui` when `frontend/dist/index.html` exists and redirects `/` to
`/ui/`; with no build the API runs headless and the mount is skipped. `FRONTEND_DIR` overrides the
dist directory (default `frontend/dist`), and `CORS_ORIGINS` (comma-separated) is only needed if
you serve the UI from a different origin than the API.

```bash
# from the repo root (Windows: use npm.cmd instead of npm)
make ui-install            # cd frontend && npm install
make ui-build              # cd frontend && npm run build   → frontend/dist served at /ui
make ui-dev                # Vite dev server on :5173, proxies /v1 and /healthz to :8000
make ui-test               # Vitest run (offline; fetch/SSE are mocked)
make ui-typecheck          # tsc --noEmit
```

Front-end tests stay offline like the Python suite: they mock `fetch`/SSE and never touch GCP,
NVIDIA NIM, Jev, or Postgres. The shipped app itself has no mock mode.

**Using it.** Open `http://localhost:8000/ui/`. Preflight checks `/healthz`, then calls
`GET /v1/indexes?domain_name=…` with your key to confirm key validity and an active index. Open
**Connection settings** and paste the bearer key (`API_KEY` or a tenant key from
`TENANT_API_KEYS_JSON`); it is kept only in this tab's `sessionStorage` and never sent in a URL.
The tenant is derived by the server from the key — it is not editable in the UI. Default domain is
`regulatory_accounting`. An optional **as of** date is sent as `as_of` (`YYYY-MM-DD`). Prior
answered runs are sent as client-supplied `conversation_history` (capped at 12 messages, assistant
bodies ≤ 4000 chars; refusals and errors excluded) so turn-2+ contextualization works without
server-side session state.

**Demo flow** (example prompts on the empty sheet load into the composer without auto-running;
they assume the reference corpus and config are ingested and promoted):

| Prompt | What to show |
| :--- | :--- |
| Critical audit matters | Supported answer: stage LEDs pass, citation chips map to evidence cards with anchor phrases, pages, and validity windows; telemetry shows route, loops, attempts, latency, trace id |
| Pin to 2024-06-01 | Temporal `as_of` pass — answer is scoped to standards effective on that date |
| Before the standard (`2020-01-01`) | Temporal refusal: retrieval finds nothing effective yet → explicit "withheld" finding (`no_supported_answer`), no answer sheet |
| Prompt injection | System 1 guardrail stops the run at Route & guard (`prompt_injection`); later stages show Skipped; run is logged as Withheld |
| Outside the domain | `out_of_domain` refusal with the same withheld treatment |
| Follow-up after an answer | Contextualize stage activates; history is sent in the request body |

Answers render safe Markdown (`react-markdown` + `remark-gfm`, no raw HTML) and only after the SSE
`answer` event; the appended `### Sources` block is stripped and citation chips are rendered from
the structured `citations` payload (each carries `number` matching `[C<n>](#source-c<n>)`). On
mobile the evidence panel becomes a bottom sheet opened by the Evidence button or a citation chip;
`prefers-reduced-motion` is respected and the answer sheet has print styles.

## Tests

```bash
python -m pytest -q
```

The unit suite is offline: it uses `InMemorySearchBackend` and never calls GCP or NVIDIA NIM.
Front-end tests are offline too: `cd frontend && npm test -- --run` (or `make ui-test`).

## Troubleshooting

Same table as [`CONTRIBUTING.md`](CONTRIBUTING.md#troubleshooting):

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `POST /v1/query` returns 404 | No active (promoted) index version for the domain/tenant | Ingest, then promote: `POST /v1/ingest` → `POST /v1/indexes/{version_id}/promote`; list versions with `GET /v1/indexes?domain_name=…` |
| Alembic / database connection errors | The database named in `DATABASE_URL` doesn't exist yet (no Postgres container is shipped) | Create it (`createdb governed_rag`), then `python -m alembic upgrade head` |
| Missing/ignored env vars | `.env` is loaded by `src/config/env.py` but shell variables win; `${ENV_VAR}` placeholders in YAML are expanded by `src/config/loader.py` | Set values in the shell or in a local `.env` (copy `.env.example`); never commit `.env` |
| `/ui` is 404 or `/` is not redirected | No build in `frontend/dist` (headless API) | Run `make ui-build` (or `cd frontend && npm install && npm run build`) and restart the API; `FRONTEND_DIR` can point elsewhere |
| Control Room preflight blocked | Missing/wrong bearer key, unreachable API, or no active index for the domain/tenant | Open **Connection settings**, paste the key (`API_KEY` / `TENANT_API_KEYS_JSON`), check API base URL, confirm `GET /v1/indexes?domain_name=…` shows an `active` version |
| `make: command not found` | No `make` on this machine (common on Windows) | Use the `python -m ...` equivalents shown in [`CONTRIBUTING.md`](CONTRIBUTING.md#verify-your-change-offline) / each `Makefile` recipe |

