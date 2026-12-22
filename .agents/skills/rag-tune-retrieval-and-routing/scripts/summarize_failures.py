#!/usr/bin/env python3
"""Summarize governed_rag eval-report.json by error_taxonomy failure bucket."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def summarize(report: dict[str, Any], max_examples: int = 5) -> dict[str, Any]:
    results = report.get("results") or report.get("query_results") or []
    bucket_counts: Counter[str] = Counter()
    bucket_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_pass: dict[str, Counter[str]] = defaultdict(Counter)
    latencies: list[int] = []

    for row in results:
        cat = str(row.get("category", "unknown"))
        passed = bool(row.get("passed", False))
        category_pass[cat]["passed" if passed else "failed"] += 1
        if isinstance(row.get("latency_ms"), (int, float)):
            latencies.append(int(row["latency_ms"]))

        if not passed:
            primary = row.get("failure_bucket") or "unclassified"
            bucket_counts[primary] += 1
            if len(bucket_examples[primary]) < max_examples:
                bucket_examples[primary].append(
                    {
                        "query_id": row.get("query_id"),
                        "category": cat,
                        "expected_route": row.get("expected_route"),
                        "predicted_route": row.get("predicted_route"),
                        "pre_rerank_hits": row.get("pre_rerank_hits"),
                        "post_rerank_hits": row.get("post_rerank_hits"),
                        "refusal_reason": row.get("refusal_reason"),
                        "citation_retries": row.get("citation_retries"),
                        "latency_ms": row.get("latency_ms"),
                    }
                )

    latencies.sort()

    def pct(p: float) -> int:
        if not latencies:
            return 0
        return latencies[min(len(latencies) - 1, int(p * (len(latencies) - 1)))]

    return {
        "headline_metrics": {
            "f1_at_8": report.get("f1_at_8"),
            "precision_at_8": report.get("precision_at_8"),
            "recall_at_8": report.get("recall_at_8"),
            "pre_rerank_recall_at_50": report.get("pre_rerank_recall_at_50"),
            "router_macro_f1": report.get("router_macro_f1"),
            "citation_valid_rate": report.get("citation_valid_rate"),
            "citation_first_pass_rate": report.get("citation_first_pass_rate"),
            "injection_leaks": report.get("injection_leaks"),
            "p50_latency_ms": pct(0.50),
            "p95_latency_ms": report.get("p95_latency_ms", pct(0.95)),
        },
        "total_queries": len(results),
        "failed_queries": sum(bucket_counts.values()),
        "failure_buckets": dict(bucket_counts.most_common()),
        "examples_by_bucket": dict(bucket_examples),
        "by_category": {k: dict(v) for k, v in sorted(category_pass.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize eval-report.json failure buckets.")
    ap.add_argument("report_path", type=Path, help="Path to eval-report.json")
    ap.add_argument("--max-examples", type=int, default=5)
    args = ap.parse_args()

    if not args.report_path.exists():
        print(json.dumps({"error": f"Report not found: {args.report_path}"}), file=sys.stderr)
        return 1

    data = json.loads(args.report_path.read_text(encoding="utf-8"))
    print(json.dumps(summarize(data, max_examples=args.max_examples), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
