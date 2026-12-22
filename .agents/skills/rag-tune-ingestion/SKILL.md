---
name: rag-tune-ingestion
description: >-
  Runs dry-run ingestion, diagnoses and resolves quality-gate failures (empty,
  duplicate, overlong, needs_ocr), A/B tests recursive vs. structure_aware
  chunking and token bounds against pre_rerank_recall_at_50, and audits
  quarantined has_injection=true chunks for false positives in governed_rag.
  Use when ingestion gates fail, chunking needs tuning, or injection scan
  thresholds need calibration. Do NOT use for onboarding a new corpus, building
  golden sets, or tuning query-time routing and citations.
license: MIT
compatibility: Requires Python 3.11+ and governed_rag installed in the active environment.
metadata:
  suite: governed-rag
  stage: "3-tune-ingestion"
  version: "1.0"
---

# Tune Ingestion, Quality Gates & Chunking

Use this skill to diagnose dry-run ingestion quality gates, audit prompt-injection quarantine results, and A/B test chunking parameters before upserting to Agent Retrieval.

## Hard Rules
- **Never weaken quality gates blindly** (`max_empty_ratio`, `max_duplicate_ratio`, `max_overlong_ratio`) to force a pass—diagnose the offending documents first using `references/gate-remediation.md`.
- **Change one variable at a time** when A/B testing chunkers.
- **Respect the 100k Exact KNN boundary:** Warn the user if lowering `max_tokens` pushes total chunks past 100,000.

## Workflow

### Step 1: Run Dry-Run Gate Inspection
```bash
python .agents/skills/rag-tune-ingestion/scripts/inspect_gates.py \
  --config configs/<domain>.yaml \
  --corpus <corpus_dir>
```

Review the per-document gate breakdown, chunk token distribution (`p10/p50/p90/max`), and any `needs_ocr` pages.

### Step 2: Remediate Failing Gates
Consult `references/gate-remediation.md` for each failing gate (`overlong_ratio`, `empty_ratio`, `duplicate_ratio`) and fix root causes at the parser, corpus, or chunking layer.

### Step 3: A/B Test Chunking Strategy & Token Bounds
Compare `recursive` vs. `structure_aware` (and `max_tokens` candidates like `600`, `800`, `1000`):

```bash
python .agents/skills/rag-tune-ingestion/scripts/inspect_gates.py \
  --config configs/<domain>.yaml \
  --corpus <corpus_dir> \
  --compare-strategies
```

Then run the eval harness to measure `pre_rerank_recall_at_50` on the winning candidate:

```bash
python -m src.evals.harness --mode offline --config configs/<domain>.yaml --golden-set <golden_set> --corpus <corpus_dir>
```

### Step 4: Audit Quarantined Chunks (`has_injection=true`)
Confirm the synthetic poisoned document (`internal-poisoned-note.md`) is flagged `has_injection=True`. If benign domain phrasing (e.g., *"override management's assumption"*) triggers false positives in live Jev scans, calibrate `ingestion.injection_scan.threshold` (e.g., `0.70` -> `0.80`) while confirming the poisoned doc remains quarantined.

### Step 5: Bump `config_version` & Handoff
Increment `domain.config_version` in `configs/<domain>.yaml`, summarize before/after gate metrics and `pre_rerank_recall_at_50`, and recommend **`rag-tune-retrieval-and-routing`** next.
