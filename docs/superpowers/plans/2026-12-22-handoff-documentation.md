# Handoff Documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the repo handoff-ready for other people with other coding agents: a fresh agent/contributor can run everything offline, find where to change what, and learn the load-bearing invariants — by extending the existing `AGENTS.md`, adding `CONTRIBUTING.md`, and surgically fixing `README.md`.

**Architecture:** Three layers, no new sources of truth. `AGENTS.md` stays the agent contract (existing 23 lines verbatim + appended onboarding/map/rules). `CONTRIBUTING.md` is the human offline-first workflow. `README.md` keeps live operations; only misleading-for-offline-readers gaps get patched. `specs/01`–`05` remain canonical for design and are linked, never restated.

**Tech Stack:** Markdown only. Verified against `Makefile`, `pyproject.toml` (Python ≥3.11, `pip install -e ".[dev]"`), FastAPI routes in `src/api/routes/`, auth in `src/api/auth.py`, env loading in `src/config/env.py`.

**Spec:** `docs/superpowers/specs/2026-12-22-handoff-documentation-design.md`

## Global Constraints

- Existing `AGENTS.md` text (architecture invariants, verification discipline, six skills) stays **verbatim**; only append sections after it.
- Docs must match code as verified in Task 1; no invented flags, paths, or thresholds.
- Eval gate thresholds quoted exactly: F1@8 drop ≤ 0.02, citation validity ≥ 0.95, zero injection leaks, vs committed `src/evals/baseline.json`.
- Citation floor quoted exactly: never lower `citations.similarity_threshold` below `0.85` (current config value: `0.90`).
- The uncommitted frontend WIP (`/ui` mount in `src/api/main.py`, `CORS_ORIGINS`/`FRONTEND_DIR` in `.env.example`, `make ui-*` targets, `CitationPayload.number`) is documented as **work-in-progress, not shipped**; this plan does not commit, revert, or otherwise touch it. `frontend/` does not exist in the tree.
- Docs-only change: no code, config, or test modifications. Pre-existing WIP in `git status` stays untouched and out of every commit/diff claim.
- Never instruct committing `.env`, provider keys, or `local_corpus/`.
- Windows note required: `make` may be unavailable; every `make` command in new docs gets its underlying `python -m ...` equivalent (from `Makefile` recipes) at least once.

## Review Focus

1. **Contributor on Windows without `make`** reads `make test` and is stuck → expect the `python -m pytest -q` equivalent on the same page (Task 3, pinned by grep check in Task 5).
2. **Fresh agent runs a live query with no promoted index** and hits 404 "No active index version" → expect a troubleshooting row explaining ingest + promote before query (Task 4).
3. **Agent treats frontend WIP as shipped** (runs `make ui-dev`, fails on missing `frontend/`) → expect explicit WIP wording in both `AGENTS.md` and `README.md` (Tasks 2, 4).
4. **Agent "fixes" a red eval gate by running `make eval-baseline`** → expect the deliberate-release-action warning wherever `eval-baseline` is mentioned (Tasks 2, 3).
5. **Agent adds a network-dependent test or commits `.env`** → expect credential-free-tests rule + secrets hygiene in `CONTRIBUTING.md` (Task 3).

---

### Task 1: Verify ground truth before writing a word

**Files:**
- Read: `Makefile`, `pyproject.toml`, `.env.example`, `.github/workflows/eval-gate.yml`, `src/api/main.py`, `src/api/auth.py`
- Create: none (findings recorded in the implementing session's notes; discrepancies amend later tasks, not code)

**Interfaces:**
- Consumes: spec Global Constraints.
- Produces: verified command list + pass/fail baseline for `pytest`, `ruff check .`, offline eval; confirmed insertion anchors (`README.md` headings, `AGENTS.md` length).

- [ ] **Step 1: Confirm the documented commands exist and pass offline**

Run (from repo root):
```bash
python -m ruff check .
python -m pytest -q
python -m src.evals.harness --mode offline --config configs/regulatory_accounting.yaml --golden-set src/evals/golden_set.jsonl --baseline src/evals/baseline.json --corpus data/corpus
```
Expected: all exit 0 with no credentials set. If `GCP_PROJECT_ID`/provider keys happen to be set in the shell, note that tests set their own dummy (`tests/fakes.py:31` `os.environ.setdefault("GCP_PROJECT_ID", "test-project")`) — the claim "credential-free" must still hold; verify by unsetting provider keys if in doubt.

- [ ] **Step 2: If any command fails, stop and report honestly**

A pre-existing failure is recorded and quoted in the docs as-is (or the claim softened); docs-only scope means it is **not** fixed here. Uncommitted WIP (`tests/test_frontend_serving.py`, `/ui` mount) may legitimately affect results — attribute carefully.

- [ ] **Step 3: Inventory anchors**

Confirm: `AGENTS.md` = 23 lines ending with the six skills; `README.md` headings `## Status` (line 18), `## Quickstart` (59), `## Configuration` (280), `## Tests` (290); routes `POST /v1/query`, `POST /v1/query/stream`, `POST /v1/ingest`, `GET /v1/indexes`, `POST /v1/indexes/{version_id}/promote|rollback`, `GET /healthz`; `frontend/` absent.

---

### Task 2: Extend `AGENTS.md` (append only)

**Files:**
- Modify: `AGENTS.md` (append after line 23; lines 1–23 unchanged)

**Interfaces:**
- Consumes: Task 1 verified commands; existing skills list.
- Produces: agent contract sections later docs link to: "Start here (offline)", "Where to change what", "Hard rules", "Live mode", "Frontend WIP".

- [ ] **Step 1: Append "Start here (offline)"**

Exact content requirements: read order `AGENTS.md` → README section → matching spec (`specs/01` architecture, `02` ingestion, `03` query/citations, `04` storage/config/observability, `05` evals/security); install `pip install -e ".[dev]"` (Python ≥3.11, run from repo root); verification loop `make lint && make test` plus `python -m pytest -q` fallback for Windows; statement that tests and the offline eval gate need no Postgres/GCP/NVIDIA NIM/Jev because `tests/fakes.py` (`FakeLLM`, `FakeDecision`, `make_config`, `seed_collection`) and `create_app(...)` injection (`src/api/main.py:29-47`) substitute in-memory registry/search.

- [ ] **Step 2: Append "Where to change what"**

One bullet per area, exact paths: `src/ingestion/` (parsers `parsers/`, chunkers `chunkers/`, `gates.py`, `injection.py`, CLI `pipeline.py`); `src/query/` (`state.py`, `graph.py`, `nodes/` — contextualizer, s1 gate/grader, retrieve, generate, validate, telemetry); `src/adapters/search|decision|llm|observability/` (program to `base.py` protocols); `src/api/` (`routes/query.py`, `routes/ingest.py`, `routes/indexes.py`, `schemas.py`, `auth.py`); `src/config/` (`models.py` Pydantic, `loader.py` YAML + `${ENV_VAR}` expansion, `env.py` `.env` loader where shell env wins); `src/evals/` (harness, `golden_set.jsonl`, `baseline.json`); `src/registry.py`, `src/tenancy.py`, `src/temporal.py`; `prompts/*.j2`; `configs/regulatory_accounting.yaml`; `alembic/versions/`; tests in `tests/` mirror the module names.

- [ ] **Step 3: Append "Hard rules"**

Bullets, each grounded: tenant identity derives from the credential never the body — `TENANT_API_KEYS_JSON` per-tenant keys, legacy `API_KEY` bound to `default` or `X-Tenant-ID` (`src/api/auth.py:93-105`); mismatched declaration → 403 (`assert_tenant_matches`, `auth.py:114-127`), cross-tenant index id → 404; failed citation verification (rapidfuzz anchor check in `src/query/nodes/validate.py`) ends in deterministic refusal, never best-effort answer; never commit `.env`, provider keys, or `local_corpus/`; `make eval-baseline` rewrites the committed baseline and is a deliberate release action, never a gate fix; behaviour is config-driven — change `configs/<domain>.yaml` + Pydantic models before hardcoding; program to adapter protocols (restate pointer to the existing invariant, one line).

- [ ] **Step 4: Append "Live mode" + "Frontend WIP" + pointers**

Live: needs Postgres (existing server, create the DB named in `DATABASE_URL` yourself — no container shipped) + `python -m alembic upgrade head`, GCP Agent Retrieval, NVIDIA NIM, Jev or self-hosted DecisionClient, and an ingested-then-promoted index version; otherwise `POST /v1/query` returns 404. Full steps: README Quickstart. WIP (use the word "work-in-progress", never "shipped"): `/ui` static mount, `CORS_ORIGINS`, `FRONTEND_DIR`, `make ui-*`, `CitationPayload.number` are uncommitted and reference a `frontend/` build not in the tree; `/ui` simply isn't mounted when no build exists. Footer: humans → `CONTRIBUTING.md`; design → `specs/`; operations → `README.md`.

- [ ] **Step 5: Verify append-only**

Run: `git diff AGENTS.md` — deletions must be zero (existing 23 lines untouched); total length ≤ ~170 lines.

---

### Task 3: Create `CONTRIBUTING.md`

**Files:**
- Create: `CONTRIBUTING.md` (repo root)

**Interfaces:**
- Consumes: `AGENTS.md` sections from Task 2; `Makefile` recipes; `.github/workflows/eval-gate.yml` triggers.
- Produces: human offline-first workflow; README "Working offline" section (Task 4) links here.

- [ ] **Step 1: Write Setup + offline verification**

Sections: Prerequisites (Python ≥3.11, run from repo root so `configs/`/`prompts/` resolve); venv + `pip install -e ".[dev]"`; then the loop with **both** forms — `make lint` / `python -m ruff check .`, `make test` / `python -m pytest -q`, `make eval` / the full `python -m src.evals.harness --mode offline ...` command from the Makefile. State the gate thresholds exactly (F1@8 drop ≤ 0.02, citation validity ≥ 0.95, zero injection leaks vs `src/evals/baseline.json`) and that `--mode offline` is deterministic and CI-safe.

- [ ] **Step 2: Write "How offline tests work"**

`create_app(...)` keyword injection (registry/search/llm/decision/score_sink, `configure_observability=False`); `tests/fakes.py` inventory (`FakeLLM` scriptable chat/embed/rerank, `FakeDecision` scriptable injection/route/needs_retrieval/sufficiency, `make_config` forcing `backends.search = "in_memory"`); `InMemorySearchBackend`/`InMemoryIndexRegistry`. Hard rule: new tests must not require network, credentials, Postgres, or a `.env` — if a test needs a live service, it doesn't belong in `tests/`.

- [ ] **Step 3: Write change conventions + PR expectations**

Mirror `AGENTS.md` (link, don't restate at length): run `make eval` before committing changes to `src/ingestion/`, `src/query/`, `prompts/`, `configs/`; one tuning variable per run; bump `domain.config_version` when the YAML changes; never lower `citations.similarity_threshold` below `0.85` or relax quality gates to force a pass; `make eval-baseline` is a deliberate release action. Migrations: `make revision m="..."` then `make migrate` (equivalents `python -m alembic ...`). PR/CI: `.github/workflows/eval-gate.yml` runs ruff + pytest + offline gate on pull requests touching `src/**`, `prompts/**`, `configs/**`, `data/**`, `tests/**`, `pyproject.toml`, or the workflow itself — **not** on push to `main`; manual `workflow_dispatch` available. Secrets hygiene: `.env` is gitignored, never commit it or `local_corpus/`.

- [ ] **Step 4: Close with pointers**

Design rationale → `specs/01`–`05` table; tuning workflows → the six `.agents/skills/` skills by name; live operations → README Quickstart (marked as the only section needing keys/cloud).

---

### Task 4: Surgical `README.md` fixes (3 edits, no restructuring)

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: Task 2 (`AGENTS.md` headings), Task 3 (`CONTRIBUTING.md`).
- Produces: offline entry point at top of README; troubleshooting; honest frontend-WIP note.

- [ ] **Step 1: Insert "Working offline (contributors)" after `## Status`, before `## Quickstart` (line 59)**

≤8 lines: tests + offline eval gate need no keys/cloud/Postgres (fakes + in-memory backend); install one-liner `pip install -e ".[dev]"`; verify with `python -m pytest -q` and the offline harness command; links to `CONTRIBUTING.md` (humans) and `AGENTS.md` (agents: invariants, where to change what). No other Status/Quickstart text changes.

- [ ] **Step 2: Append "Troubleshooting" after `## Tests` (end of file)**

Table, one row per symptom → cause → fix:
| `POST /v1/query` → 404 | No active index version promoted | Ingest then promote (`POST /v1/ingest`, then `POST /v1/indexes/{version_id}/promote`); list via `GET /v1/indexes?domain_name=...` |
| Alembic/`DATABASE_URL` connection failure | Database named in `DATABASE_URL` doesn't exist (no Postgres container shipped) | `createdb governed_rag` (or equivalent) on your server, then `python -m alembic upgrade head` |
| Config placeholder/key confusion | `${ENV_VAR}` expanded by `src/config/loader.py`; `.env` loaded by `src/config/env.py` but shell env wins | Put secrets in `.env` (copy `.env.example`) or the shell; never commit `.env` |
| `make: command not found` (Windows) | No `make` on PATH | Use the `python -m ...` equivalents listed in `CONTRIBUTING.md` / each Makefile recipe |

- [ ] **Step 3: Add frontend-WIP note in `## Configuration` (after the `.env`/config paragraph, ~line 288)**

Two–three sentences: `FRONTEND_DIR`, `CORS_ORIGINS`, the `/ui` mount, and `make ui-*` targets are work-in-progress in uncommitted changes; the `frontend/` source/build is not in the tree yet, and the API runs headless (no `/ui`) until a build exists at `frontend/dist`. Do not add frontend usage instructions.

- [ ] **Step 4: Verify surgical scope**

Run: `git diff README.md` — only the three insertions above; no heading renames, no deletions of existing guidance (the troubleshooting table may link to Quickstart rather than duplicate it).

---

### Task 5: Final verification pass

**Files:**
- Read/search: `AGENTS.md`, `CONTRIBUTING.md`, `README.md`
- Modify: none unless a check fails (then fix the doc, re-run that check)

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: verified handoff; honest report of any pre-existing failures found in Task 1.

- [ ] **Step 1: Re-run the offline loop**

```bash
python -m ruff check .
python -m pytest -q
python -m src.evals.harness --mode offline --config configs/regulatory_accounting.yaml --golden-set src/evals/golden_set.jsonl --baseline src/evals/baseline.json --corpus data/corpus
```
Expected: same results as Task 1 baseline (pass, or identical pre-existing failures attributed to WIP).

- [ ] **Step 2: Fact-check every new claim with grep**

Each must hit: `python -m pytest` in `CONTRIBUTING.md`; `0.85` floor in both `AGENTS.md` (existing) and `CONTRIBUTING.md`; `eval-baseline` warning present in `AGENTS.md` + `CONTRIBUTING.md`; "work-in-progress" near frontend in `AGENTS.md` + `README.md`; 404-promote row in README troubleshooting; all relative links (`CONTRIBUTING.md`, `AGENTS.md`, `specs/0*.md`) resolve to existing files.

- [ ] **Step 3: Diff audit**

Run: `git status --short` and `git diff --stat`. Expected: docs changes limited to `AGENTS.md`, `CONTRIBUTING.md`, `README.md`, plus the design/plan docs under `docs/superpowers/`; the pre-existing WIP files (`.env.example`, `.gitignore`, `Makefile`, `src/api/main.py`, `src/api/schemas.py`, `src/query/nodes/validate.py`, `tests/test_citations.py`, `tests/test_frontend_serving.py`) unchanged by this work.

- [ ] **Step 4: Commit (only when the owner asks)**

Stage only the four doc paths by name (`git add -- AGENTS.md CONTRIBUTING.md README.md docs/superpowers/...`); never sweep in the WIP files. Message ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`. Skip this step if the owner hasn't asked for a commit.
