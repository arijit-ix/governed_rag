---
name: rag-release-and-rollback
description: >-
  Executes the governed_rag production release and rollback workflow: runs
  candidate Collection evaluation, verifies regression gates against
  baseline.json, atomically promotes or rolls back active_collection_id in
  PostgreSQL, updates baseline.json, and manages optional Agent Retrieval ANN
  Index teardown (make ann-up / make ann-down) to keep idle serving cost at $0.
  Use when promoting a new corpus/config release, rolling back a regression, or
  managing ANN indexes. Do NOT use for corpus profiling or iterative tuning.
license: MIT
compatibility: Requires Python 3.11+, governed_rag, PostgreSQL access, and gcloud CLI for ANN operations.
metadata:
  suite: governed-rag
  stage: "6-release-rollback"
  version: "1.0"
---

# Release Promotion, Rollback & ANN Cost Hygiene

Use this skill to safely promote a validated candidate Collection to active traffic, roll back a regression, or tear down optional Agent Retrieval ANN indexes.

## Hard Rules
- **Never promote** if any release gate fails (`f1_at_8` drop > `0.02`, `citation_valid_rate < 0.95`, or `injection_leaks > 0`).
- **Never auto-delete** the previously active Collection on promote—retain it for instant rollback until post-release smoke tests pass.
- **Require explicit user confirmation** before destructive actions (`delete_index()`, `make ann-down` on a production Collection, or overwriting `src/evals/baseline.json`).

## Workflow

Follow the exact commands in `references/release-checklist.md`:

1. **Pre-Flight Check:** Confirm the candidate `version_id` in `index_versions` has `status = 'building'` (not `'gated_failed'`) and `domain.config_version` was bumped.
2. **Run Candidate Release Eval:** Execute `make eval-live CONFIG=configs/<domain>.yaml` against the candidate Collection and inspect the gate verdict against `src/evals/baseline.json`.
3. **Atomic Promote:** Call `POST /v1/indexes/{version_id}/promote` (authenticated with Bearer `API_KEY`), then run a live smoke test against `POST /v1/query`.
4. **Update Baseline (On Confirmed Improvement):** With user approval, update `src/evals/baseline.json` and commit it alongside `configs/<domain>.yaml`.
5. **ANN Cost Hygiene:** If `make ann-up` was used for benchmarking, confirm running `make ann-down` afterward so the Collection falls back to Exact KNN ($0 idle serving cost).
6. **Instant Rollback (If Needed):** Call `POST /v1/indexes/{prior_version_id}/rollback` and re-run the `/v1/query` smoke test.
