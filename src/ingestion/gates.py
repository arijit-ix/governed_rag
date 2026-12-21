"""Deterministic ingestion quality gates (specs/02 §5)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any

from rapidfuzz import fuzz

from src.ingestion.ir import Chunk

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_NEAR_DUPLICATE_RATIO = 0.92
_MINHASH_PERMUTATIONS = 32
_LSH_BANDS = 4
_LSH_ROWS = _MINHASH_PERMUTATIONS // _LSH_BANDS
_PRIME = (1 << 61) - 1
_COEFFICIENTS = [(a, b) for a, b in zip(
    (int.from_bytes(hashlib.blake2b(f"a{i}".encode(), digest_size=8).digest(), "big") % _PRIME for i in range(_MINHASH_PERMUTATIONS)),
    (int.from_bytes(hashlib.blake2b(f"b{i}".encode(), digest_size=8).digest(), "big") % _PRIME for i in range(_MINHASH_PERMUTATIONS)),
    strict=True,
)]


@dataclass(frozen=True)
class GateThresholds:
    max_empty_ratio: float = 0.15
    max_duplicate_ratio: float = 0.05
    max_overlong_ratio: float = 0.35


@dataclass(frozen=True)
class GateReport:
    empty_ratio: float
    duplicate_ratio: float
    overlong_ratio: float
    passed: bool
    failures: tuple[str, ...] = ()
    chunk_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failures"] = list(self.failures)
        return data


def normalize_for_duplicate_detection(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def _token_digest(token: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big"
    ) % _PRIME


def _minhash_signature(normalized: str) -> tuple[int, ...]:
    """MinHash over unique word tokens (Jaccard similarity estimator)."""
    tokens = set(_WORD_RE.findall(normalized))
    if not tokens:
        return tuple([0] * _MINHASH_PERMUTATIONS)
    digests = [_token_digest(token) for token in tokens]
    signature: list[int] = []
    for a, b in _COEFFICIENTS:
        signature.append(min((a * value + b) % _PRIME for value in digests))
    return tuple(signature)


def _duplicate_ratio(chunks: list[Chunk]) -> float:
    """Fraction of chunks that are normalized-exact or near duplicates.

    Exact duplicates are caught with a hash map. Near duplicates use MinHash LSH
    (`_LSH_BANDS` bands of `_LSH_ROWS` rows) to generate candidate pairs cheaply, then verify
    each candidate with `rapidfuzz.fuzz.ratio >= 0.92` so only true paraphrases are counted.
    """
    if not chunks:
        return 0.0
    normalized_texts: list[str] = []
    exact_index: dict[str, int] = {}
    bands: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(_LSH_BANDS)]
    duplicates = 0
    for chunk in chunks:
        normalized = normalize_for_duplicate_detection(chunk.content)
        is_duplicate = False
        signature: tuple[int, ...] = ()
        if normalized in exact_index:
            is_duplicate = True
        else:
            signature = _minhash_signature(normalized)
            candidate_indices: set[int] = set()
            for band_index in range(_LSH_BANDS):
                start = band_index * _LSH_ROWS
                key = signature[start : start + _LSH_ROWS]
                candidate_indices.update(bands[band_index].get(key, ()))
            for index in candidate_indices:
                if (
                    fuzz.ratio(normalized, normalized_texts[index]) / 100.0
                    >= _NEAR_DUPLICATE_RATIO
                ):
                    is_duplicate = True
                    break
        if is_duplicate:
            duplicates += 1
        else:
            exact_index[normalized] = len(normalized_texts)
            for band_index in range(_LSH_BANDS):
                start = band_index * _LSH_ROWS
                key = signature[start : start + _LSH_ROWS]
                bands[band_index].setdefault(key, []).append(len(normalized_texts))
        normalized_texts.append(normalized)
    return duplicates / len(chunks)


def evaluate_gates(
    chunks: list[Chunk],
    thresholds: GateThresholds,
    *,
    min_tokens: int = 100,
    max_tokens: int = 1000,
    pre_cap_overlong_ratio: float | None = None,
) -> GateReport:
    """Compute corpus health ratios and decide whether the batch passes.

    `pre_cap_overlong_ratio` should be supplied by the pipeline from the chunker output before
    the token capper; when omitted, chunks currently over `max_tokens` are counted.
    """
    if not chunks:
        return GateReport(
            empty_ratio=0.0,
            duplicate_ratio=0.0,
            overlong_ratio=0.0,
            passed=False,
            failures=("no_chunks",),
            chunk_count=0,
        )

    total = len(chunks)
    empty_count = sum(
        1 for chunk in chunks if chunk.token_count < min_tokens or not chunk.content.strip()
    )
    empty_ratio = empty_count / total
    duplicate_ratio = _duplicate_ratio(chunks)
    if pre_cap_overlong_ratio is None:
        overlong_ratio = sum(1 for chunk in chunks if chunk.token_count > max_tokens) / total
    else:
        overlong_ratio = pre_cap_overlong_ratio

    failures: list[str] = []
    if empty_ratio > thresholds.max_empty_ratio:
        failures.append("empty_ratio")
    if duplicate_ratio > thresholds.max_duplicate_ratio:
        failures.append("duplicate_ratio")
    if overlong_ratio > thresholds.max_overlong_ratio:
        failures.append("overlong_ratio")

    return GateReport(
        empty_ratio=empty_ratio,
        duplicate_ratio=duplicate_ratio,
        overlong_ratio=overlong_ratio,
        passed=not failures,
        failures=tuple(failures),
        chunk_count=total,
    )
