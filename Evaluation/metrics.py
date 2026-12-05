"""Information retrieval, reranking, citation, faithfulness, numeric, and memory metrics."""

from __future__ import annotations

import math
from typing import Any


def recall_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 1.0
    hits = sum(1 for rel in relevances[:k] if rel > 0)
    return min(1.0, hits / total_relevant)


def mrr_at_k(relevances: list[int], k: int) -> float:
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevances: list[int], k: int) -> float:
    sliced = relevances[:k]
    if not sliced or sum(sliced) == 0:
        return 0.0
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(sliced, start=1))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, start=1))
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def check_numeric_accuracy(answer_text: str, expected_numbers: list[str]) -> float:
    if not expected_numbers:
        return 1.0
    hits = sum(1 for num in expected_numbers if num.lower() in answer_text.lower())
    return hits / len(expected_numbers)


def check_citation_accuracy(
    citations: list[dict[str, Any]],
    *,
    expected_filename: str | None,
    expected_pages: list[int],
) -> float:
    if not expected_filename or not expected_pages:
        return 1.0 if not citations else 0.0
    if not citations:
        return 0.0
    for cit in citations:
        if cit.get("document_name") == expected_filename:
            p_start = int(cit.get("page_start", 0))
            p_end = int(cit.get("page_end", 0))
            if any(p_start <= ep <= p_end for ep in expected_pages):
                return 1.0
    return 0.0
