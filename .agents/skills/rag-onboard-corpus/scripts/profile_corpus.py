#!/usr/bin/env python3
"""Deterministic corpus profiler for governed_rag onboarding.

Scans a raw document directory, parses a representative sample through
`src.ingestion.parsers`, and emits a JSON report with format counts,
scanned-PDF density, heading richness, projected chunk volume, and
candidate metadata keys.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked from anywhere
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.parsers import PARSER_REGISTRY, get_parser  # noqa: E402
from src.ingestion.tokens import count_tokens  # noqa: E402

SUPPORTED_EXTS = {k for k in PARSER_REGISTRY if k.startswith(".")}
EXACT_KNN_LIMIT = 100_000


def _collect_files(corpus_dir: Path) -> tuple[list[Path], Counter[str]]:
    supported: list[Path] = []
    unsupported: Counter[str] = Counter()
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        if ext in SUPPORTED_EXTS:
            supported.append(path)
        else:
            unsupported[ext or "<no_ext>"] += 1
    return supported, unsupported


def _sample_evenly(paths: list[Path], limit: int) -> list[Path]:
    if len(paths) <= limit:
        return paths
    step = len(paths) / limit
    return [paths[min(len(paths) - 1, int(i * step))] for i in range(limit)]


def profile_corpus(corpus_dir: Path, sample_size: int = 20, target_max_tokens: int = 1000) -> dict[str, Any]:
    supported, unsupported = _collect_files(corpus_dir)
    ext_counts = Counter(p.suffix.lower() for p in supported)
    sampled = _sample_evenly(supported, sample_size)

    doc_tokens: list[int] = []
    section_tokens: list[int] = []
    heading_depths: list[int] = []
    docs_with_nested_headings = 0
    total_pdf_pages = 0
    needs_ocr_pages = 0
    parse_errors: list[dict[str, str]] = []
    metadata_keys: Counter[str] = Counter()
    sample_titles: list[str] = []
    sample_headings: list[str] = []

    for path in sampled:
        ext = path.suffix.lower()
        try:
            parser = get_parser(extension=ext)
            parsed = parser.parse(
                path.read_bytes(),
                {"doc_id": path.stem, "source_uri": str(path), "title": path.stem},
            )
        except Exception as exc:  # pragma: no cover - defensive CLI reporting
            parse_errors.append({"file": str(path), "error": str(exc)})
            continue

        tokens = count_tokens(parsed.full_text)
        doc_tokens.append(tokens)
        if parsed.title and len(sample_titles) < 15:
            sample_titles.append(parsed.title)

        for key in parsed.metadata:
            metadata_keys[key] += 1

        max_depth = 0
        current_section_tokens = 0
        page_chars: Counter[int] = Counter()
        for block in parsed.blocks:
            if block.block_type == "heading":
                level = block.heading_level or 1
                max_depth = max(max_depth, level)
                if len(sample_headings) < 30 and block.text.strip():
                    sample_headings.append(block.text.strip())
                if current_section_tokens > 0:
                    section_tokens.append(current_section_tokens)
                    current_section_tokens = 0
            else:
                current_section_tokens += count_tokens(block.text)
            if block.page_number is not None:
                page_chars[block.page_number] += len(block.text.strip())

        if current_section_tokens > 0:
            section_tokens.append(current_section_tokens)

        heading_depths.append(max_depth)
        if max_depth >= 2:
            docs_with_nested_headings += 1

        if ext == ".pdf":
            ocr_flagged = parsed.metadata.get("needs_ocr_pages") or []
            if page_chars:
                total_pdf_pages += len(page_chars)
                needs_ocr_pages += sum(1 for c in page_chars.values() if c < 50)
            elif ocr_flagged:
                total_pdf_pages += len(ocr_flagged)
                needs_ocr_pages += len(ocr_flagged)

    parsed_count = len(doc_tokens)
    avg_tokens = statistics.mean(doc_tokens) if doc_tokens else 0.0
    projected_total_tokens = int(avg_tokens * len(supported))
    effective_chunk_tokens = max(1, int(target_max_tokens * 0.75))
    projected_chunks = math.ceil(projected_total_tokens / effective_chunk_tokens) if projected_total_tokens else 0
    nested_heading_ratio = (docs_with_nested_headings / parsed_count) if parsed_count else 0.0
    ocr_ratio = (needs_ocr_pages / total_pdf_pages) if total_pdf_pages else 0.0

    # Directory depth / folder names as metadata candidates
    parent_folders = Counter(p.parent.name for p in supported if p.parent != corpus_dir)

    return {
        "corpus_dir": str(corpus_dir),
        "total_supported_files": len(supported),
        "supported_by_extension": dict(ext_counts),
        "unsupported_by_extension": dict(unsupported),
        "sampled_files": len(sampled),
        "parsed_successfully": parsed_count,
        "parse_errors": parse_errors,
        "pdf_health": {
            "sampled_pdf_pages": total_pdf_pages,
            "low_text_pages_under_50_chars": needs_ocr_pages,
            "needs_ocr_ratio": round(ocr_ratio, 4),
        },
        "structure": {
            "docs_with_nested_headings_ratio": round(nested_heading_ratio, 4),
            "avg_max_heading_depth": round(statistics.mean(heading_depths), 2) if heading_depths else 0.0,
            "median_section_tokens": int(statistics.median(section_tokens)) if section_tokens else 0,
            "p95_section_tokens": int(sorted(section_tokens)[int(0.95 * (len(section_tokens) - 1))]) if section_tokens else 0,
            "recommended_chunker": "structure_aware" if nested_heading_ratio >= 0.5 else "recursive",
        },
        "scale_estimate": {
            "avg_tokens_per_doc": int(avg_tokens),
            "projected_total_tokens": projected_total_tokens,
            "projected_chunks_at_max_tokens": projected_chunks,
            "exceeds_exact_knn_100k_limit": projected_chunks > EXACT_KNN_LIMIT,
            "recommended_search_mode": "ann_index" if projected_chunks > EXACT_KNN_LIMIT else "exact_knn",
        },
        "metadata_candidates": {
            "parser_metadata_keys": dict(metadata_keys.most_common(15)),
            "subdirectory_names": dict(parent_folders.most_common(15)),
        },
        "vocabulary_sample": {
            "titles": sample_titles,
            "headings": sample_headings,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile a raw document directory for governed_rag.")
    ap.add_argument("corpus_dir", type=Path, help="Directory containing raw documents.")
    ap.add_argument("--sample-size", type=int, default=20, help="Max files to parse for profiling.")
    ap.add_argument("--max-tokens", type=int, default=1000, help="Target max_tokens for chunk projection.")
    args = ap.parse_args()

    if not args.corpus_dir.exists() or not args.corpus_dir.is_dir():
        print(json.dumps({"error": f"Directory not found: {args.corpus_dir}"}), file=sys.stderr)
        return 1

    report = profile_corpus(args.corpus_dir, sample_size=args.sample_size, target_max_tokens=args.max_tokens)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
