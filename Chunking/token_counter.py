"""Fast local token estimator and sentence segmentation helpers."""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|\n+")


def count_tokens(text: str) -> int:
    """Deterministic local subword-calibrated token counter (offline, zero network calls)."""
    if not text or not text.strip():
        return 0
    pieces = _TOKEN_RE.findall(text)
    if not pieces:
        return 0
    # Calibration factor ~1.18 accounts for BPE splitting of long technical words/numbers
    return max(1, int(math.ceil(len(pieces) * 1.18)))


def split_sentences(text: str) -> list[str]:
    """Split text into sentence-like segments preserving non-empty content."""
    if not text or not text.strip():
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return parts if parts else [text.strip()]
