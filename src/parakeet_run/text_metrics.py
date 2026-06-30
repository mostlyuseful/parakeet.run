"""Transcript normalization and ASR error-rate metrics."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_transcript(text: str) -> str:
    """Normalize transcript text before WER/CER comparison.

    The normalization intentionally ignores casing and punctuation so tests do not
    fail on harmless formatting differences between decoders.
    """

    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_WORD_RE.findall(normalized))


def _levenshtein(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)

    previous = list(range(len(hypothesis) + 1))
    for ref_index, ref_item in enumerate(reference, start=1):
        current = [ref_index]
        for hyp_index, hyp_item in enumerate(hypothesis, start=1):
            substitution_cost = 0 if ref_item == hyp_item else 1
            current.append(
                min(
                    previous[hyp_index] + 1,
                    current[hyp_index - 1] + 1,
                    previous[hyp_index - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute WER over already-normalized or raw transcript strings."""

    ref_words = normalize_transcript(reference).split()
    hyp_words = normalize_transcript(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute CER over normalized transcript characters, including spaces."""

    ref_text = normalize_transcript(reference)
    hyp_text = normalize_transcript(hypothesis)
    if not ref_text:
        return 0.0 if not hyp_text else 1.0
    return _levenshtein(tuple(ref_text), tuple(hyp_text)) / len(ref_text)
