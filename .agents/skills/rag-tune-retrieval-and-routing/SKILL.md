---
name: rag-tune-retrieval-and-routing
description: >-
  Diagnoses retrieval, reranking, and System 1 routing failures from
  eval-report.json using error_taxonomy.py buckets, then calibrates
  routing.policy, min_confidence, rerank_high/low_threshold fast paths, top_k,
  and latency_budget_ms in governed_rag. Use when router_macro_f1, Recall@8,
  F1@8, or p95 latency regresses. Do NOT use for ingestion gates, chunking,
  or prompt/citation formatting issues.
license: MIT
compatibility: Requires Python 3.11+ and governed_rag installed in the active environment.
metadata:
  suite: governed-rag
  stage: "4-tune-retrieval-routing"
  version: "1.0"
---

# Tune Retrieval, Reranking & System 1 Routing

Use this skill to turn `eval-report.json` failure buckets into single-variable, measurable config improvements.

## Hard Rules
- **Never tune `routing` and `retrieval` in the same iteration**—you must know which lever moved `F1@8` and `router_macro_f1`.
- **Zero-tolerance security invariant:** Revert immediately if any change causes `injection_leaks > 0`.

## Workflow

### Step 1: Run Eval & Summarize Failure Buckets
```bash
python -m src.evals.harness \
  --mode live \
  --config configs/<domain>.yaml \
  --golden-set <golden_set_path> \
  --baseline src/evals/baseline.json \
  --json-out eval-report.json

python .agents/skills/rag-tune-retrieval-and-routing/scripts/summarize_failures.py eval-report.json
```

### Step 2: Fix System 1 Routing First
Consult `references/tuning-playbook.md`:
- **`router_false_reject`:** Add missing domain terms/acronyms to `routing.policy` in `configs/<domain>.yaml` before lowering `routing.min_confidence`.
- **`router_false_accept`:** Add explicit negative exclusions to `routing.policy` or raise `routing.min_confidence` (e.g., `0.70` -> `0.78`).

### Step 3: Fix Retrieval & Rerank Buckets (One Variable Per Run)
- **`retrieval_miss`:** Raise `retrieval.top_k_initial` (e.g., `50` -> `75`). If `pre_rerank_recall_at_50` remains low, hand back to **`rag-tune-ingestion`**.
- **`reranker_drop`:** Raise `retrieval.top_k_rerank` (e.g., `8` -> `10`) or verify section breadcrumbs are active.
- **`chunk_boundary_split`:** Raise `retrieval.rerank_high_threshold` (e.g., `0.80` -> `0.85`) so borderline hits reach the System 1 Sufficiency Grader and trigger `needs_expansion`.
- **High `p95_latency_ms`:** Widen the fast-path band slightly or reduce `max_search_loops` from `2` to `1`.

### Step 4: Re-Measure, Bump Version & Handoff
Re-run the harness, verify `injection_leaks == 0` and net improvement in `F1@8` / `router_macro_f1`, bump `domain.config_version`, and recommend **`rag-tune-citations-and-prompts`** next.
