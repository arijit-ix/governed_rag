---
name: rag-onboard-corpus
description: >-
  Profiles a raw document directory (PDF, DOCX, HTML, Markdown) and scaffolds a
  validated domain YAML config, metadata_schema, and initial System 1 routing
  policy for governed_rag. Use when onboarding a new document repository, setting
  up a new domain config, or inspecting a corpus before ingestion. Do NOT use for
  tuning chunkers, building golden sets, or running evals.
license: MIT
compatibility: Requires Python 3.11+ and governed_rag installed in the active environment.
metadata:
  suite: governed-rag
  stage: "1-onboard"
  version: "1.0"
---

# Onboard a Corpus into `governed_rag`

Use this skill to inspect a developer's raw document directory and produce a schema-validated `configs/<domain_name>.yaml` tailored to that corpus.

## Inputs to Confirm
Before editing any files, confirm with the user:
1. Path to the raw corpus directory (e.g., `data/my_corpus`).
2. Target `domain_name` in `snake_case` (e.g., `internal_compliance`).
3. Whether multi-tenancy (`tenant_id`) or temporal `"as of"` queries (`effective_from` / `effective_until`) are required.

## Workflow

### Step 1: Run the Deterministic Corpus Profiler
Run the bundled profiler script first—do not manually skim raw files in context:

```bash
python .agents/skills/rag-onboard-corpus/scripts/profile_corpus.py <corpus_dir> --sample-size 20
```

Summarize the JSON output in a concise table covering:
- Supported file counts (`pdf`, `docx`, `html`, `md`) vs. unsupported extensions.
- Scanned PDF risk (`needs_ocr` page ratio).
- Structural richness (% of docs with `heading_level >= 2`, median section tokens).
- Projected total chunk count at `max_tokens=1000`.
- Candidate metadata keys and sample document titles/headings.

**Pause and ask the user** if >20% of files are unsupported formats or scanned PDFs before proceeding.

### Step 2: Design `metadata_schema` and `routing.policy`
- **Strict Agent Retrieval rule:** Agent Retrieval Collections do **not** support `additionalProperties=True`. Every custom filterable field must be explicitly listed in `metadata_schema` with a type (`string`, `integer`, `number`, or `boolean`).
- Draft `routing.policy` using concrete domain terminology drawn from the profiler's sampled titles and H1/H2 headings, plus explicit out-of-domain boundaries.
- Pick initial defaults from the profile:
  - `ingestion.chunking.strategy`: `structure_aware` if >=50% of sampled docs have multi-level headings; otherwise `recursive`.
  - `agent_retrieval.search_mode`: `exact_knn` if projected chunks <= 100,000 ($0 idle serving cost); `ann_index` if > 100,000.

### Step 3: Scaffold `configs/<domain_name>.yaml`
- Start from `assets/domain_template.yaml`.
- If `configs/<domain_name>.yaml` already exists, diff against it rather than silently overwriting custom thresholds.
- Never hardcode secrets or GCP project IDs—preserve `${GCP_PROJECT_ID}` and `${SELF_HOSTED_DECISION_BASE_URL}` placeholders.

### Step 4: Validate with Pydantic
Verify the new config loads cleanly through the repository's loader:

```bash
python -c "from src.config.loader import load_domain_config; cfg = load_domain_config('configs/<domain_name>.yaml'); print('OK:', cfg.domain.name, cfg.domain.config_version)"
```

### Step 5: Handoff
Report the created config path, key defaults chosen, and any corpus warnings (unsupported files, scanned PDFs, >100k chunk projection). Recommend running **`rag-build-golden-set`** next.
