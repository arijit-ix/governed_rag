#!/usr/bin/env python3
"""Inspect citation validation failures and repair retries from eval-report.json."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def inspect_errors(report: dict[str, Any]) -> dict[str, Any]:
    results = report.get("results") or report.get("query_results") or []
    reason_counts: Counter[str] = Counter()
    retry_counts: Counter[int] = Counter()
    paraphrase_misses: list[dict[str, Any]] = []
    likely_hallucinations: list[dict[str, Any]] = []
    other_failures: list[dict[str, Any]] = []

    for row in results:
        retries = int(row.get("citation_retries") or 0)
        retry_counts[retries] += 1
        citations_valid = bool(row.get("citations_valid", True))
        bucket = row.get("failure_bucket")
        details = row.get("details") or {}
        errors = details.get("citation_errors") or []

        if citations_valid and retries == 0 and bucket not in {
            "citation_strict_false_negative",
            "hallucinated_synthesis",
        }:
            continue

        entry = {
            "query_id": row.get("query_id"),
            "category": row.get("category"),
            "failure_bucket": bucket,
            "citations_valid": citations_valid,
            "citation_retries": retries,
            "refusal_reason": row.get("refusal_reason"),
            "citation_errors": errors,
        }

        if not errors:
            if bucket == "hallucinated_synthesis":
                likely_hallucinations.append(entry)
            else:
                other_failures.append(entry)
            continue

        for err in errors:
            reason = str(err.get("reason", "unknown"))
            reason_counts[reason] += 1
            score = float(err.get("best_score") or 0.0)
            if reason == "low_similarity" and score >= 0.78:
                paraphrase_misses.append(entry)
                break
            if reason == "unknown_chunk_id" or (reason == "low_similarity" and score < 0.60):
                likely_hallucinations.append(entry)
                break
        else:
            other_failures.append(entry)

    return {
        "citation_valid_rate": report.get("citation_valid_rate"),
        "citation_first_pass_rate": report.get("citation_first_pass_rate"),
        "retry_distribution": {str(k): v for k, v in sorted(retry_counts.items())},
        "error_reason_counts": dict(reason_counts.most_common()),
        "paraphrase_or_formatting_misses": paraphrase_misses[:15],
        "likely_hallucinations": likely_hallucinations[:15],
        "other_citation_issues": other_failures[:15],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect citation errors in governed_rag eval-report.json.")
    ap.add_argument("report_path", type=Path, help="Path to eval-report.json")
    args = ap.parse_args()

    if not args.report_path.exists():
        print(json.dumps({"error": f"Report not found: {args.report_path}"}), file=sys.stderr)
        return 1

    data = json.loads(args.report_path.read_text(encoding="utf-8"))
    print(json.dumps(inspect_errors(data), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
