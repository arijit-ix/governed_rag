"""Deterministic token counting and token-bounded splitting (specs/02 §3).

Uses `tiktoken`'s `cl100k_base` encoding as a fast, offline proxy for the embedding and
generation context windows. Chunking deliberately breaks on word boundaries so chunks stay
readable while never exceeding the configured token ceiling.
"""

from __future__ import annotations

import re
from functools import lru_cache

import tiktoken

_ENCODING_NAME = "cl100k_base"
_ATOM_RE = re.compile(r"\S+\s*", re.DOTALL)


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(_ENCODING_NAME)


def count_tokens(text: str) -> int:
    if not text or not text.strip():
        return 0
    return len(_encoding().encode(text, disallowed_special=()))


def _split_long_atom(atom: str, atom_start: int, max_tokens: int) -> list[tuple[str, int, int]]:
    """Split an atom larger than `max_tokens` on exact token boundaries."""
    enc = _encoding()
    tokens = enc.encode(atom, disallowed_special=())
    _, offsets = enc.decode_with_offsets(tokens)
    pieces: list[tuple[str, int, int]] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        char_start = offsets[start]
        char_end = offsets[end] if end < len(tokens) else len(atom)
        piece = atom[char_start:char_end]
        if piece:
            pieces.append((piece, atom_start + char_start, atom_start + char_end))
        start = end
    return pieces


def _atoms(text: str, max_tokens: int) -> list[tuple[str, int, int]]:
    atoms: list[tuple[str, int, int]] = []
    for match in _ATOM_RE.finditer(text):
        atom = match.group(0)
        atom_start = match.start()
        if count_tokens(atom) > max_tokens:
            atoms.extend(_split_long_atom(atom, atom_start, max_tokens))
        else:
            atoms.append((atom, atom_start, match.end()))
    return atoms


def split_text_by_tokens(
    text: str, max_tokens: int, overlap_tokens: int = 0
) -> list[tuple[int, int]]:
    """Return `(char_start, char_end)` spans of at most `max_tokens` each.

    Spans are trimmed of leading/trailing whitespace. Overlap is expressed in approximate
    tokens and never prevents forward progress.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be non-negative")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be < max_tokens")
    if not text or not text.strip():
        return []

    atoms = _atoms(text, max_tokens)
    atom_tokens = [count_tokens(atom[0]) for atom in atoms]
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(atoms):
        start_i = i
        total = 0
        j = i
        while j < len(atoms) and (j == i or total + atom_tokens[j] <= max_tokens):
            total += atom_tokens[j]
            j += 1
        char_start = atoms[start_i][1]
        char_end = atoms[j - 1][2]
        while char_start < char_end and text[char_start].isspace():
            char_start += 1
        while char_end > char_start and text[char_end - 1].isspace():
            char_end -= 1
        if char_end > char_start:
            spans.append((char_start, char_end))
        if j >= len(atoms):
            break
        if overlap_tokens == 0:
            i = j
            continue
        next_i = j
        overlap = 0
        while next_i > start_i + 1:
            candidate = atom_tokens[next_i - 1]
            if overlap + candidate > overlap_tokens:
                break
            overlap += candidate
            next_i -= 1
        i = max(next_i, start_i + 1)
    return spans
