"""Metric helpers shared by Phase 2 evaluation and the Phase 3 ablation."""
from __future__ import annotations

from ..citations import BRACKET_RE, extract_citations, is_insufficient, split_claims


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    return float(any(g in ranked[:k] for g in gold))


def reciprocal_rank(ranked: list[str], gold: list[str]) -> float:
    for r, cid in enumerate(ranked, start=1):
        if cid in gold:
            return 1.0 / r
    return 0.0


def format_ok(raw: str, allowed: set[str]) -> bool:
    """Format compliance of the RAW model output: either the exact fallback string, or every
    sentence carries >= 1 citation and every cited ID was actually in the context."""
    if is_insufficient(raw):
        return True
    claims = split_claims(raw)
    if not claims:
        return False
    cited = extract_citations(raw)
    return all(c["citations"] for c in claims) and bool(cited) and all(c in allowed for c in cited)


def strip_citations(text: str) -> str:
    return BRACKET_RE.sub("", text or "").replace(" .", ".").strip()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None
