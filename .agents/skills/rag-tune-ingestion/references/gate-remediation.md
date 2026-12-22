# Ingestion Quality-Gate Remediation Playbook

| Failing Gate | Likely Root Cause | Primary Fix | Last Resort |
| :--- | :--- | :--- | :--- |
| **`overlong_ratio` (> 0.35)** | PDF or HTML heading detection failed, collapsing whole chapters into a single block before token capping. | Inspect `ParsedDocument.blocks` on the failing `doc_id`; improve heading extraction or switch that corpus to `recursive` with `max_tokens: 800`. | Only raise `max_overlong_ratio` if the corpus genuinely consists of long undivided legal clauses. |
| **`empty_ratio` (> 0.15)** | Boilerplate-heavy HTML, slide-like PDFs, or scanned pages (`needs_ocr=True`). | Check `needs_ocr` pages; strip boilerplate in the HTML parser; tune `min_tokens` (e.g., `100` -> `60`) so short headings/notes merge cleanly within `section_path`. | Filter out empty/cover-page files before ingestion. |
| **`duplicate_ratio` (> 0.05)** | Repeated page headers/footers, identical legal disclaimers, or duplicate file copies in `<corpus_dir>`. | Deduplicate raw files first; strip recurring boilerplate headers in the parser. | Raise `max_duplicate_ratio` slightly only if regulatory templates legitimately repeat identical clauses. |
| **False-positive `has_injection=True`** | Dense compliance/audit language (*"override management controls"*, *"ignore prior guidance"*) tripping the System 1 `Noul` threshold. | Inspect flagged snippets; raise `ingestion.injection_scan.threshold` incrementally (`0.70` -> `0.78` -> `0.85`) while asserting the synthetic poisoned doc stays flagged. | Never disable `injection_scan.enabled` in production. |
