#!/usr/bin/env python3
"""Deterministic validator for governed_rag golden_set.jsonl files.

Checks:
1. Schema validity via `src.evals.harness.parse_golden_query` + unique query_ids.
2. Live anchor resolution against parsed documents in `--corpus`.
3. Slice balance (~50% in-domain, ~20% multi-turn, ~15% OOD/unanswerable, ~15% adversarial).
4. Anti-echo lexical overlap check (flags queries copying >70% of heading tokens).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rapidfuzz import fuzz  # noqa: E402

from src.evals.harness import parse_golden_query  # noqa: E402
from src.ingestion.parsers import PARSER_REGISTRY, get_parser  # noqa: E402

SUPPORTED_EXTS = {k for k in PARSER_REGISTRY if k.startswith(".")}
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _load_corpus_anchors(corpus_dir: Path) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        parser = get_parser(extension=path.suffix.lower())
        parsed = parser.parse(
            path.read_bytes(),
            {"doc_id": path.stem, "source_uri": str(path), "title": path.stem},
        )
        section_paths: set[tuple[str, ...]] = set()
        pages: set[int] = set()
        for block in parsed.blocks:
            if block.section_path:
                section_paths.add(tuple(block.section_path))
            if block.page_number is not None:
                pages.add(block.page_number)
        docs[parsed.doc_id] = {
            "section_paths": section_paths,
            "pages": pages,
            "path": str(path),
        }
    return docs


def _classify_slice(category: str, expected_route: str, expected_refusal: bool, has_history: bool) -> str:
    cat = category.lower()
    if expected_route == "injection" or "injection" in cat:
        return "adversarial"
    if has_history or "multi_turn" in cat:
        return "multi_turn"
    if expected_route == "out_of_domain" or expected_refusal or "unanswerable" in cat or "out_of_domain" in cat:
        return "ood_unanswerable"
    return "in_domain"


def validate(golden_set_path: Path, corpus_dir: Path, tolerance: float = 0.08) -> dict[str, Any]:
    docs = _load_corpus_anchors(corpus_dir)
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    slice_counts: Counter[str] = Counter()
    total = 0

    with golden_set_path.open("r", encoding="utf-8") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total += 1
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {lineno}: invalid JSON ({exc})")
                continue

            if "chunk_id" in raw or any("chunk_id" in a for a in (raw.get("expected_anchors") or [])):
                errors.append(f"Line {lineno}: forbidden chunk_id anchor found; use doc_id + section_path/page_numbers.")

            try:
                gq = parse_golden_query(raw)
            except Exception as exc:
                errors.append(f"Line {lineno}: schema error ({exc})")
                continue

            if gq.query_id in seen_ids:
                errors.append(f"Line {lineno}: duplicate query_id {gq.query_id!r}")
            seen_ids.add(gq.query_id)

            bucket = _classify_slice(gq.category, gq.expected_route, gq.expected_refusal, bool(gq.history))
            slice_counts[bucket] += 1

            if bucket == "multi_turn" and not gq.history:
                errors.append(f"{gq.query_id}: multi-turn query must include non-empty history.")

            q_toks = _tokens(gq.query)
            for anchor in gq.expected_anchors:
                if anchor.doc_id not in docs:
                    errors.append(f"{gq.query_id}: anchor doc_id {anchor.doc_id!r} not found in {corpus_dir}.")
                    continue
                doc_info = docs[anchor.doc_id]
                if anchor.section_path:
                    target = tuple(anchor.section_path)
                    # Prefix or exact match against parsed section paths
                    matched = any(
                        sp[: len(target)] == target or sp == target
                        for sp in doc_info["section_paths"]
                    )
                    if not matched:
                        candidates = [" > ".join(sp) for sp in sorted(doc_info["section_paths"])]
                        target_str = " > ".join(target)
                        best = max(candidates, key=lambda c: fuzz.ratio(target_str, c)) if candidates else "<none>"
                        errors.append(
                            f"{gq.query_id}: section_path {list(target)!r} not found in {anchor.doc_id!r} "
                            f"(closest: {best!r})"
                        )
                    else:
                        heading_toks = _tokens(" ".join(target))
                        if heading_toks and q_toks and (len(q_toks & heading_toks) / len(q_toks)) > 0.70:
                            warnings.append(f"{gq.query_id}: high lexical echo (>70%) with heading {list(target)!r}")
                if anchor.page_numbers and doc_info["pages"]:
                    missing_pages = [p for p in anchor.page_numbers if p not in doc_info["pages"]]
                    if missing_pages:
                        errors.append(f"{gq.query_id}: page_numbers {missing_pages} not present in {anchor.doc_id!r}")

    targets = {
        "in_domain": 0.50,
        "multi_turn": 0.20,
        "ood_unanswerable": 0.15,
        "adversarial": 0.15,
    }
    ratios = {k: round(slice_counts[k] / total, 4) if total else 0.0 for k in targets}
    for k, target in targets.items():
        if total and abs(ratios[k] - target) > tolerance:
            warnings.append(
                f"Slice '{k}' ratio is {ratios[k]:.2%} (target {target:.0%} +/- {tolerance:.0%})."
            )

    if total < 30:
        warnings.append(f"Only {total} queries found; recommend 60-100 (or 30-40 for tiny corpora).")

    return {
        "golden_set": str(golden_set_path),
        "corpus_dir": str(corpus_dir),
        "total_queries": total,
        "slice_counts": dict(slice_counts),
        "slice_ratios": ratios,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "passed": len(errors) == 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate governed_rag golden_set.jsonl against a corpus.")
    ap.add_argument("--golden-set", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=0.08)
    args = ap.parse_args()

    report = validate(args.golden_set, args.corpus, tolerance=args.tolerance)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
