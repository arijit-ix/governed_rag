# Contributing to Governed RAG

Developer-first workflow. The short version: **everything below runs offline** —
no API keys, no Postgres, no GCP. Live setup is only needed to run real queries
(see the [README Quickstart](README.md#quickstart)).

Coding agents: start with [`AGENTS.md`](AGENTS.md) — it holds the architecture
invariants and hard rules. This file is the human-facing workflow.

## Prerequisites

- Python ≥ 3.11
- Run commands from the repository root, so `configs/` and `prompts/` resolve.
- (Optional) `make` — Windows users without `make` can run the underlying
  `python -m ...` commands shown next to each target below.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Unix: source .venv/bin/activate
pip install -e ".[dev]"        # or: make install
```

No `.env` is needed for development or tests. Copy `.env.example` to `.env`
only when running the API against live providers.

## Verify your change (offline)

```bash
make lint        # python -m ruff check .
make test        # python -m pytest -q
make eval        # offline golden-set gate (EVAL_MODE=offline by default)
```

`make eval` expands to:

```bash
python -m src.evals.harness --mode offline \
  --config configs/regulatory_accounting.yaml \
  --golden-set src/evals/golden_set.jsonl \
  --baseline src/evals/baseline.json \
  --corpus data/corpus
```

The offline gate is deterministic and CI-safe (in-memory corpus, fake
LLM/decision/reranker). It fails when, versus the committed
`src/evals/baseline.json`:

- `F1@8` drops by more than **0.02**, or
- citation validity falls below **0.95**, or
- any prompt-injection case leaks (must stay zero).

### Re-measuring the baseline

`make eval-baseline` rewrites the committed `src/evals/baseline.json`. That is a
**deliberate release action, not a fix for a red gate** — only run it when you
intentionally change retrieval/generation behaviour and have reviewed the new
numbers (see the [README Evaluations section](README.md#evaluations)).

## How the offline tests work

The suite never touches the network or credentials:

- `tests/fakes.py` — `FakeLLM` (scriptable chat/embed/rerank), `FakeDecision`
  (scriptable injection probability, route, `needs_retrieval`, sufficiency),
  `make_config()` (loads the real domain YAML, forces the in-memory search
  backend), `seed_collection()` for graph tests.
- `create_app(...)` in `src/api/main.py` accepts injected registry, search
  backend, LLM, decision client, and score sink, plus
  `configure_observability=False` — API tests use `InMemoryIndexRegistry` and
  `InMemorySearchBackend` end to end.
- **Rule for new tests:** they must not require network access, credentials, a
  running Postgres, or a `.env` file. If a scenario needs a live service, it
  belongs in a manual/live check, not in `tests/`.

## Change conventions

These mirror `AGENTS.md`; that file is the binding version.

- Run `make eval` **before committing** changes to `src/ingestion/`,
  `src/query/`, `prompts/`, or `configs/`.
- Change **one tuning variable per run**; bump `domain.config_version` in
  `configs/<domain>.yaml` whenever the YAML changes.
- Never lower `citations.similarity_threshold` below `0.85`, and never relax
  ingestion quality gates, just to force a pass.
- Failed citation verification ends in the deterministic
  `"No supported answer."` refusal — never weaken this to best-effort answers.
- Tenant identity comes from the credential (API key), never from the request
  body. See `AGENTS.md` Hard rules and the README
  [Multi-tenancy section](README.md#multi-tenancy).
- Migrations: `make revision m="describe the change"` then `make migrate`
  (equivalents: `python -m alembic revision --autogenerate -m "..."`,
  `python -m alembic upgrade head`). Create the target database first —
  no Postgres container is shipped.
- Format with `make fmt` (`python -m ruff format .`); lint must stay clean.

## Pull requests & CI

CI (`.github/workflows/eval-gate.yml`) runs ruff, the unit suite, and the
offline eval gate against the committed baseline. It triggers on pull requests
touching `src/**`, `prompts/**`, `configs/**`, `data/**`, `tests/**`,
`pyproject.toml`, or the workflow itself — **not** on push to `main`. You can
also start it manually via `workflow_dispatch`. Make sure the three commands
under [Verify your change](#verify-your-change-offline) pass locally first.

Never commit secrets: `.env` is gitignored — keep it that way, and never commit
provider keys or the private `local_corpus/` directory.

## Go deeper

- **Design rationale:** [`specs/`](specs/) — architecture (01), ingestion (02),
  query/citations (03), storage/config/observability (04), evals/security (05).
  The specs are canonical; propose spec changes when behaviour intentionally
  changes.
- **Tuning workflows:** the six skills in `.agents/skills/` — corpus
  onboarding, golden-set building, ingestion tuning, retrieval/routing tuning,
  citation/prompt tuning, release/rollback (`rag-*` `SKILL.md` files).
- **Live operations:** README Quickstart, Evaluations, Observability,
  Multi-tenancy, Temporal queries, Self-hosted DecisionClient, Optional ANN.
- **Front-end:** the React/Vite Control Room under `frontend/` is
  work-in-progress and not yet committed; a fresh clone runs the API headless
  (no `/ui`). See `AGENTS.md` "Front-end status".

## Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `POST /v1/query` returns 404 | No active (promoted) index version for the domain/tenant | Ingest, then promote: `POST /v1/ingest` → `POST /v1/indexes/{version_id}/promote`; list versions with `GET /v1/indexes?domain_name=…` |
| Alembic / database connection errors | The database named in `DATABASE_URL` doesn't exist yet (no Postgres container is shipped) | Create it (`createdb governed_rag`), then `python -m alembic upgrade head` |
| Missing/ignored env vars | `.env` is loaded by `src/config/env.py` but shell variables win; `${ENV_VAR}` placeholders in YAML are expanded by `src/config/loader.py` | Set values in the shell or in a local `.env` (copy `.env.example`); never commit `.env` |
| `make: command not found` | No `make` on this machine (common on Windows) | Use the `python -m ...` equivalents shown above / in each `Makefile` recipe |
