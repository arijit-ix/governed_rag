---
name: rag-tune-citations-and-prompts
description: >-
  Diagnoses citation validation failures (citation_strict_false_negative vs.
  hallucinated_synthesis) and iterates on Jinja2 prompts (generator.j2,
  contextualizer.j2, reformulator.j2) and citation thresholds in governed_rag
  to maximize citation_first_pass_rate without weakening grounding. Use when
  citation validity drops, repair retries spike, or multi-turn contextualization
  drifts. Do NOT use for ingestion or retrieval/reranker tuning.
license: MIT
compatibility: Requires Python 3.11+ and governed_rag installed in the active environment.
metadata:
  suite: governed-rag
  stage: "5-tune-citations-prompts"
  version: "1.0"
---

# Tune Citations & Jinja2 Prompts

Use this skill to maximize `citation_first_pass_rate` (avoiding expensive 70B LLM repair retries) while preserving strict deterministic grounding.

## Required Jinja2 Template Variables (Do Not Break)
- `prompts/generator.j2`: `chunks`, `citation_errors`, `draft_answer`, `standalone_query`, `conversation_history`.
- `prompts/contextualizer.j2`: `conversation_history`, `user_message`.
- `prompts/reformulator.j2`: `standalone_query`, `search_queries` (check current template before editing).

## Hard Rules
- **Fix prompts before touching thresholds.** Never drop `citations.similarity_threshold` below `0.85`.
- Keep `citations.fallback_mode: "refuse"` for regulated/audit domains.

## Workflow

### Step 1: Inspect Citation Failures
```bash
python .agents/skills/rag-tune-citations-and-prompts/scripts/inspect_citation_errors.py eval-report.json
```

Separate failures into:
- **Formatting / paraphrase misses** (`low_similarity` with score `0.80–0.89`, or ellipses `...` inserted inside quotes).
- **True hallucinations** (`unknown_chunk_id` or `low_similarity` < `0.60`).
- **Multi-turn drift** (failures concentrated in `multi_turn_followup`).

### Step 2: Iterate on `prompts/*.j2`
- **Paraphrasing / ellipses:** Add explicit negative examples in `prompts/generator.j2` forbidding `...` inside anchor quotes and requiring short 5–12 word verbatim spans copied character-for-character from `[C<n>]`.
- **Repair loop thrashing (`citation_retries == 2`):** Ensure the `citation_errors` block in `generator.j2` instructs patching *only* the failing markers.
- **Multi-turn failures:** Tighten `prompts/contextualizer.j2` to resolve pronouns without inventing new constraints.

### Step 3: Re-Measure & Verify
Re-run `make test` (specifically `tests/test_citations.py` and `tests/test_query_graph.py`) and the eval harness. Verify `citation_valid_rate >= 0.95` and improved `citation_first_pass_rate`.

### Step 4: Handoff
Summarize prompt diffs and before/after citation metrics, then recommend **`rag-release-and-rollback`** next.
