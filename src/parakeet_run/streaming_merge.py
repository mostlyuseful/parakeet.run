"""Transcript merge helpers for overlapping-window streaming."""

from __future__ import annotations

import string


def _normalize_overlap_token(token: str) -> str:
    return token.strip(string.punctuation).lower()


def merge_overlapping_transcript(
    existing_text: str,
    window_text: str,
    *,
    mutable_tail_tokens: int = 12,
) -> str:
    """Merge a new overlapping-window transcript into the running best text.

    Keep a stable prefix, only revise the recent mutable tail, and use normalized
    overlap matching inside that tail. If no overlap is found, replace the whole
    tail with the new window text instead of appending repeated content.
    """

    existing_tokens = existing_text.split()
    window_tokens = window_text.split()
    if not existing_tokens:
        return " ".join(window_tokens)
    if not window_tokens:
        return " ".join(existing_tokens)

    stable_count = max(0, len(existing_tokens) - mutable_tail_tokens)
    stable_prefix = existing_tokens[:stable_count]
    mutable_tail = existing_tokens[stable_count:]
    normalized_tail = [_normalize_overlap_token(token) for token in mutable_tail]
    normalized_window = [_normalize_overlap_token(token) for token in window_tokens]

    max_overlap = min(len(normalized_tail), len(normalized_window), max(1, mutable_tail_tokens))
    for overlap in range(max_overlap, 0, -1):
        if normalized_tail[-overlap:] == normalized_window[:overlap]:
            return " ".join(stable_prefix + mutable_tail + window_tokens[overlap:])

    return " ".join(stable_prefix + window_tokens)
