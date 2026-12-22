# Handoff Documentation — Design

Date: 2026-12-22
Status: Approved by project owner (offline-contributor-first)

## Intent

Make the repo handoff-ready for other people working with other coding
agents, without oral knowledge from the owner. A fresh agent or contributor
should be able to (1) run everything offline with no keys/cloud, (2) find
where to change what, and (3) learn the load-bearing invariants before
breaking them.

## What already exists (keep, do not replace)

- `AGENTS.md` (23 lines, tracked): architecture invariants (three-tier
  intelligence, adapter protocols, zero-leak `has_injection`/`tenant_id`
  filters, `metadata_schema` rule, ANN cost discipline), verification
  discipline (`make lint && make test`, `make eval` on sensitive paths,
  one-variable tuning, `config_version` bumps, citation threshold floor
  0.85), and the six tuning skills under `.agents/skills/`. All six
  skill files verified present; claims spot-verified against
  `src/adapters/search/agent_retrieval.py` and
  `configs/regulatory_accounting.yaml`.
- `README.md`: human quickstart (live-first), evals, observability,
  multi-tenancy, temporal queries, self-hosted DecisionClient, ANN,
  layout, configuration, tests.
- `specs/01`–`05`: canonical design. Nothing new restates them.

## Approach chosen: B — layered, extend-don't-duplicate

Rejected: A (`AGENTS.md` only — fast, but humans opening the repo cold
still face a live-first README) and C (full `docs/` restructure —
duplicates `specs/`, two sources of truth, overkill).

### 1. `AGENTS.md` — append, keep existing 23 lines verbatim

New lean sections (target total ~120–160 lines):

- **Start here (offline)**: read order (`AGENTS.md` → relevant README
  section → relevant spec), install (`pip install -e ".[dev]"`), and the
  credential-free verification loop (`make lint && make test`,
  `make eval`). Note tests/evals-offline use `tests/fakes.py`
  (`FakeLLM`, `FakeDecision`, `make_config`) and `create_app(...)`
  dependency injection — no Postgres/GCP/NIM/Jev needed.
- **Where to change what**: map of `src/ingestion/` (parsers, chunkers,
  gates, pipeline CLI), `src/query/` (LangGraph state/nodes/graph),
  `src/adapters/{search,decision,llm,observability}` (protocols in
  `base.py`), `src/api/` (routes, schemas, auth), `src/config/`
  (Pydantic models + YAML loader), `src/evals/`, `src/registry.py`,
  `src/tenancy.py`, `src/temporal.py`, `prompts/*.j2`,
  `configs/<domain>.yaml`, `alembic/versions/`.
- **Additional hard rules** (currently only in README/code): tenant
  identity derives from the credential, never the request body
  (mismatch → 403; cross-tenant index id → 404); failed citation
  verification ends in deterministic refusal, never a best-effort
  answer; never commit `.env`, provider keys, or `local_corpus/`;
  `make eval-baseline` (rewriting `src/evals/baseline.json`) is a
  deliberate release action; domain behaviour is config-driven —
  prefer YAML/config changes over hardcoding.
- **Live mode pointer**: one short paragraph — live queries need
  Postgres + Agent Retrieval + NIM + Jev/self-hosted, migrations
  applied, and a promoted index version, otherwise `/v1/query` 404s;
  full steps stay in the README.
- **Frontend WIP note**: `/ui` serving, `CORS_ORIGINS`, `FRONTEND_DIR`,
  and `make ui-*` targets are uncommitted work-in-progress referencing
  a `frontend/` build not yet in the tree; do not treat as shipped.
- Footer pointer: human workflow in `CONTRIBUTING.md`, design in
  `specs/`, operations in `README.md`.

### 2. `CONTRIBUTING.md` — new, human-facing, offline-first

- Setup: venv, `pip install -e ".[dev]"`, run from repo root so
  `configs/` and `prompts/` resolve; Python ≥3.11.
- Offline verification loop: `make lint`, `make test` (credential-free
  via `tests/fakes.py` / in-memory backend), `make eval` (offline gate;
  thresholds F1@8 drop ≤ 0.02, citation validity ≥ 0.95, zero injection
  leaks vs committed `baseline.json`).
- How offline tests work: `create_app(...)` injection points,
  `InMemoryIndexRegistry`/`InMemorySearchBackend`, `FakeLLM`/
  `FakeDecision` scripting; rule: new tests must not require network
  or credentials.
- Change conventions mirroring `AGENTS.md`: run `make eval` before
  committing changes to `src/ingestion/`, `src/query/`, `prompts/`,
  `configs/`; one tuning variable at a time; bump
  `domain.config_version` on config changes; never lower
  `citations.similarity_threshold` below 0.85 or relax quality gates
  to force a pass; migrations via `make revision m="..."` /
  `make migrate`.
- PR expectations: CI (`.github/workflows/eval-gate.yml`) runs ruff +
  pytest + offline eval gate on PRs touching relevant paths (not on
  push to `main`); secrets hygiene (`.env` never committed).
- Pointers to `specs/` for design rationale and the six
  `.agents/skills/` tuning skills.

### 3. `README.md` — surgical fixes only

- Add a short "Working offline / contributing" section near the top
  (after Status, before Quickstart) linking `CONTRIBUTING.md` and
  `AGENTS.md`, stating tests + offline eval need no keys/cloud.
- Add a Troubleshooting table: query 404 "No active index version"
  (ingest + promote first); Alembic fails (create the DATABASE_URL
  database first, no Postgres container shipped); config secrets
  (`${ENV_VAR}` expanded by `src/config/loader.py`, `.env` loaded by
  `src/config/env.py`, shell env wins); `make` missing on Windows
  (use the underlying `python -m ...` commands from the Makefile).
- Add the frontend-WIP note alongside the Configuration section
  (`FRONTEND_DIR`/`CORS_ORIGINS` are WIP; `frontend/` not in tree).
- No restructuring, no duplicated spec content.

## Constraints

- Existing `AGENTS.md` invariant/verification/skills text stays
  verbatim; only append.
- Docs must match the code as verified during implementation
  (commands run, file paths checked); no invented flags.
- The uncommitted frontend changes in the working tree are documented
  as WIP, not shipped; implementation does not commit them.
- No new dependencies, no code changes (docs only), except verifying
  documented commands actually pass.

## Verification

1. `make test` / `python -m pytest -q` passes (docs claim offline suite).
2. `make lint` / `ruff check .` passes.
3. Offline eval gate command as documented exits 0 (or is reported
   honestly if pre-existing failure — not fixed under a docs-only change).
4. Every command/path named in new docs exists (checked against
   `Makefile`, `pyproject.toml`, filesystem).
5. `git diff` shows only `AGENTS.md`, `CONTRIBUTING.md`, `README.md`,
   and this design doc (plus plan doc); pre-existing WIP untouched.
