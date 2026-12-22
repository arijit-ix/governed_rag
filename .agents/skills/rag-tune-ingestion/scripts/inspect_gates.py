#!/usr/bin/env python3
"""Dry-run ingestion gate & chunker inspector for governed_rag.

Runs parsers, chunker, hard token capper, and deterministic quality gates
locally with zero cloud writes, outputting per-document diagnostics and
optional recursive vs. structure_aware comparisons.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.loader import load_domain_config  # noqa: E402
from src.config.models import ChunkingConfig  # noqa: E402
from src.ingestion.chunkers import get_chunker  # noqa: E402
from src.ingestion.chunkers.token_capper import apply_token_cap  # noqa: E402
from src.ingestion.gates import GateThresholds, evaluate_gates  # noqa: E402
from src.ingestion.ir import Chunk, ParsedDocument  # noqa: E402
from src.ingestion.parsers import PARSER_REGISTRY, get_parser  # noqa: E402

SUPPORTED_EXTS = {k for k in PARSER_REGISTRY if k.startswith(".")}


def _parse_corpus(corpus_dir: Path) -> list[ParsedDocument]:
    docs: list[ParsedDocument] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        parser = get_parser(extension=path.suffix.lower())
        docs.append(
            parser.parse(
                path.read_bytes(),
                {"doc_id": path.stem, "source_uri": str(path), "title": path.stem},
            )
        )
    return docs


def _evaluate_strategy(
    docs: list[ParsedDocument],
    chunk_cfg: ChunkingConfig,
    thresholds: GateThresholds,
) -> dict[str, Any]:
    chunker = get_chunker(chunk_cfg)
    all_chunks: list[Chunk] = []
    per_doc: list[dict[str, Any]] = []
    pre_cap_overlong = 0
    pre_cap_total = 0

    for doc in docs:
        raw_chunks = chunker.chunk(doc, chunk_cfg)
        doc_overlong = sum(1 for c in raw_chunks if c.token_count > chunk_cfg.max_tokens)
        pre_cap_overlong += doc_overlong
        pre_cap_total += len(raw_chunks)
        doc_overlong_ratio = (doc_overlong / len(raw_chunks)) if raw_chunks else 0.0

        capped = apply_token_cap(raw_chunks, chunk_cfg)
        doc_gate = evaluate_gates(
            capped,
            thresholds,
            min_tokens=chunk_cfg.min_tokens,
            max_tokens=chunk_cfg.max_tokens,
            pre_cap_overlong_ratio=doc_overlong_ratio,
        )
        all_chunks.extend(capped)
        per_doc.append(
            {
                "doc_id": doc.doc_id,
                "raw_chunks": len(raw_chunks),
                "capped_chunks": len(capped),
                "passed": doc_gate.passed,
                "failures": list(doc_gate.failures),
                "empty_ratio": round(doc_gate.empty_ratio, 4),
                "duplicate_ratio": round(doc_gate.duplicate_ratio, 4),
                "overlong_ratio": round(doc_gate.overlong_ratio, 4),
            }
        )

    corpus_overlong_ratio = (pre_cap_overlong / pre_cap_total) if pre_cap_total else 0.0
    corpus_gate = evaluate_gates(
        all_chunks,
        thresholds,
        min_tokens=chunk_cfg.min_tokens,
        max_tokens=chunk_cfg.max_tokens,
        pre_cap_overlong_ratio=corpus_overlong_ratio,
    )
    toks = sorted(c.token_count for c in all_chunks)

    def pct(p: float) -> int:
        if not toks:
            return 0
        return toks[min(len(toks) - 1, int(p * (len(toks) - 1)))]

    failing_docs = [d for d in per_doc if not d["passed"]]
    return {
        "strategy": chunk_cfg.strategy,
        "max_tokens": chunk_cfg.max_tokens,
        "min_tokens": chunk_cfg.min_tokens,
        "overlap_tokens": chunk_cfg.overlap_tokens,
        "corpus_gate": corpus_gate.to_dict(),
        "exceeds_exact_knn_100k": len(all_chunks) > 100_000,
        "token_distribution": {
            "min": toks[0] if toks else 0,
            "p10": pct(0.10),
            "p50": int(statistics.median(toks)) if toks else 0,
            "p90": pct(0.90),
            "max": toks[-1] if toks else 0,
        },
        "failing_documents": failing_docs,
        "total_documents": len(docs),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect governed_rag ingestion quality gates (dry-run).")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--compare-strategies", action="store_true", help="Compare recursive vs structure_aware.")
    args = ap.parse_args()

    cfg = load_domain_config(args.config)
    docs = _parse_corpus(args.corpus)
    thresholds = GateThresholds(
        max_empty_ratio=cfg.ingestion.quality_gates.max_empty_ratio,
        max_duplicate_ratio=cfg.ingestion.quality_gates.max_duplicate_ratio,
        max_overlong_ratio=cfg.ingestion.quality_gates.max_overlong_ratio,
    )

    if args.compare_strategies:
        results = {}
        for strat in ("recursive", "structure_aware"):
            alt_cfg = cfg.ingestion.chunking.model_copy(update={"strategy": strat})
            results[strat] = _evaluate_strategy(docs, alt_cfg, thresholds)
        print(json.dumps({"comparison": results}, indent=2))
        return 0

    report = _evaluate_strategy(docs, cfg.ingestion.chunking, thresholds)
    print(json.dumps(report, indent=2))
    return 0 if report["corpus_gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
