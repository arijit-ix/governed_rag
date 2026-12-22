# governed_rag — Repository Instructions for Coding Agents

## Architecture Invariants
- **Three-tier intelligence:** System 1 (`DecisionClient` — Jev or `self_hosted`) handles routing, prompt-injection scanning, and retrieval sufficiency. System 2 (`LiteLLM` + NVIDIA NIM) handles contextualization (turns 2+ only), query reformulation, and synthesis/repair. Deterministic Python handles parsing, chunking, quality gates, `rapidfuzz` citation verification, and eval metrics.
- **Pluggable boundaries:** Never import concrete adapters (`JevClient`, `AgentRetrievalBackend`) directly inside LangGraph nodes or ingestion stages. Always program against the protocols in `src/adapters/*/base.py`.
- **Zero-leak security filter:** Every `SearchBackend.search()` and `get_neighbor_chunks()` call MUST enforce `has_injection == False` (and `tenant_id` when multi-tenancy is active). Flagged chunks stay quarantined in the Collection for auditability; never silently delete them.
- **Agent Retrieval schema rule:** Google Cloud Agent Retrieval Collections do **not** support `additionalProperties=True`. Any custom filterable field must be declared in `metadata_schema` inside `configs/<domain>.yaml`.
- **Cost discipline:** Keep `agent_retrieval.search_mode: "exact_knn"` for corpora <= 100,000 chunks ($0 idle serving cost). If an ANN index is provisioned via `make ann-up`, always run `make ann-down` when idle.

## Verification & Eval Discipline
- Run `make lint && make test` after every code change.
- Run `make eval` (offline gate) before committing changes to `src/ingestion/`, `src/query/`, `prompts/`, or `configs/`.
- Change **one variable per tuning run** and bump `domain.config_version` whenever `configs/<domain>.yaml` changes.
- Never lower `citations.similarity_threshold` below `0.85` or relax ingestion quality gates just to force a pass.

## Tuning Skills (`.agents/skills/`)
1. `rag-onboard-corpus` — Profile raw docs and scaffold `configs/<domain>.yaml`.
2. `rag-build-golden-set` — Generate and validate anchor-based `golden_set.jsonl` + synthetic poisoned doc.
3. `rag-tune-ingestion` — Diagnose quality gates, audit quarantined chunks, and A/B test chunking.
4. `rag-tune-retrieval-and-routing` — Calibrate System 1 routing, rerank fast paths, and `top_k` from `error_taxonomy.py`.
5. `rag-tune-citations-and-prompts` — Iterate on `prompts/*.j2` to raise `citation_first_pass_rate`.
6. `rag-release-and-rollback` — Enforce release gates, promote/rollback `active_collection_id`, and manage ANN indexes.

## Start here (offline)

Read in this order: this file → the relevant `README.md` section → the matching spec (`specs/01` architecture, `02` ingestion, `03` query/citations, `04` storage/config/observability, `05` evals/security). The specs are canonical for design; don't restate or contradict them.

Setup (Python ≥3.11, run from the repo root so `configs/` and `prompts/` resolve):

```bash
python -m venv .venv
pip install -e ".[dev]"
make lint && make test   # Windows without make: python -m ruff check . && python -m pytest -q
make eval                # offline golden-set gate; EVAL_MODE=offline is the default
```

Tests and the offline eval gate are **credential-free**: no Postgres, GCP, NVIDIA NIM, or Jev keys needed. `tests/fakes.py` provides `FakeLLM`, `FakeDecision`, `make_config`, and `seed_collection`; `create_app(...)` in `src/api/main.py` accepts injected registry/search/LLM/decision/score-sink so tests run against in-memory backends. New tests must stay offline the same way. Human workflow: `CONTRIBUTING.md`.

## Where to change what

- `src/ingestion/` — parsers (`parsers/`), chunkers (`chunkers/`), quality gates (`gates.py`), injection scan (`injection.py`), CLI pipeline (`pipeline.py`)
- `src/query/` — LangGraph state/graph (`state.py`, `graph.py`), nodes in `nodes/` (contextualizer, `s1_gate.py`, `s1_grader.py`, retrieve, generate, `validate.py` citation checks, telemetry)
- `src/adapters/{search,decision,llm,observability}/` — concrete backends behind the `base.py` protocols; switch implementations via `configs/<domain>.yaml` `backends:`
- `src/api/` — `routes/query.py` (`POST /v1/query`, `POST /v1/query/stream`), `routes/ingest.py` (`POST /v1/ingest`), `routes/indexes.py` (`GET /v1/indexes`, promote/rollback), `schemas.py`, `auth.py`
- `src/config/` — Pydantic models (`models.py`), YAML loader with `${ENV_VAR}` expansion (`loader.py`), `.env` loader where shell env wins (`env.py`)
- `src/evals/` — golden-set harness, `golden_set.jsonl`, committed `baseline.json`, `error_taxonomy.py`
- `src/registry.py` (index versions), `src/tenancy.py`, `src/temporal.py` (`as_of` validity windows), `prompts/*.j2`, `configs/<domain>.yaml`, `alembic/versions/` (migrations)
- `tests/` mirrors module names (`test_query_graph.py`, `test_citations.py`, `test_tenancy.py`, …)

## Hard rules (in addition to the invariants above)

- **Tenant comes from the credential, never the body.** Per-tenant keys (`TENANT_API_KEYS_JSON`) bind each key to its tenant; legacy `API_KEY` binds to `default` or `X-Tenant-ID` (`src/api/auth.py`). A body/header declaring another tenant → `403`; a cross-tenant index id → `404`. Never trust caller-supplied tenant filters.
- **Citation failure means refusal.** If deterministic anchor verification (`src/query/nodes/validate.py`) still fails after repair retries, the answer is the deterministic "No supported answer." refusal — never a best-effort uncited answer. Don't lower `citations.similarity_threshold` below `0.85` to force a pass (see Verification above).
- **Secrets stay out of git.** Never commit `.env`, provider keys, or `local_corpus/`. `.env.example` documents the variables; shell environment wins over `.env`.
- **`make eval-baseline` is a deliberate release action.** It rewrites the committed `src/evals/baseline.json` gate. Never run it to make a red gate pass; a failing gate means fix the change or report it.
- **Config-driven behaviour.** Domain behaviour lives in `configs/<domain>.yaml` validated by `src/config/models.py` — change config before hardcoding; bump `domain.config_version` on YAML changes.

## Live mode

Live queries need all of: a running PostgreSQL (create the database named in `DATABASE_URL` yourself — no container is shipped) with `python -m alembic upgrade head` applied, GCP Agent Retrieval, NVIDIA NIM (LiteLLM), Jev or a self-hosted DecisionClient, and an ingested **and promoted** index version. Without an active version, `POST /v1/query` returns `404` ("No active index version"). Full steps: `README.md` Quickstart.

## Front-end: Control Room

A React + Vite + TypeScript "Control Room" UI lives in `frontend/` (chat + citations only; no index admin or ingestion UI) and is served by FastAPI at `/ui` when a build exists in `frontend/dist` (see `FRONTEND_DIR`, `CORS_ORIGINS`, and the `ui-*` Makefile targets; the Vite dev server proxies `/v1` and `/healthz` to `:8000`). Without a build the API runs headless and the `/ui` mount is skipped automatically — don't break the headless path. The shipped app talks **only to the live API** (no runtime mock/offline mode); front-end tests mock `fetch`/SSE and stay offline like the Python suite (`cd frontend && npm test -- --run`, `npm run typecheck`, `npm run build`; on Windows use `npm.cmd`). API key lives only in tab `sessionStorage`; the tenant is derived server-side from the key. The backend is stateless about conversations: `conversation_history` is client-supplied on every `POST /v1/query` and never stored server-side. Runbook and demo flow: `README.md` → "Front-end: Control Room".

Human workflow: `CONTRIBUTING.md`. Operations: `README.md`. Design: `specs/01`–`05`.

