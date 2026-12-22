# Retrieval & System 1 Routing Tuning Playbook

| Failure Bucket | Diagnostic Signal | Primary Lever (Change 1 at a Time) | Secondary Lever |
| :--- | :--- | :--- | :--- |
| **`router_false_reject`** | `expected_route=in_domain`, `predicted_route=out_of_domain` | Expand `routing.policy` with concrete domain acronyms and subdomains. | Lower `routing.min_confidence` slightly (`0.70` -> `0.65`). |
| **`router_false_accept`** | `expected_route=out_of_domain`, `predicted_route=in_domain` | Add explicit negative exclusions to `routing.policy`. | Raise `routing.min_confidence` (`0.70` -> `0.78`). |
| **`retrieval_miss`** | `pre_rerank_hits == 0` | Increase `retrieval.top_k_initial` (`50` -> `75`). | Return to `rag-tune-ingestion` to improve chunking/breadcrumbs. |
| **`reranker_drop`** | `pre_rerank_hits > 0` and `post_rerank_hits == 0` | Increase `retrieval.top_k_rerank` (`8` -> `10`). | Verify `structure_aware` section breadcrumbs are prepended to chunk text. |
| **`chunk_boundary_split`** | Answer spans adjacent paragraphs; grader bypassed | Raise `retrieval.rerank_high_threshold` (`0.80` -> `0.85`) so System 1 Sufficiency Grader triggers `needs_expansion`. | Increase `ingestion.chunking.overlap_tokens` (`100` -> `150`). |
| **p95 latency > budget** | Excessive corrective loops or grader calls | Widen fast-path thresholds (`rerank_high_threshold: 0.75`) or cap `max_search_loops: 1`. | Provision optional ANN Index (`make ann-up`) if corpus is near 100k chunks. |
