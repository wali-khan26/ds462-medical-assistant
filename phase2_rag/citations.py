"""
Citation parsing, validation and claim-level verification (bonus: automated claim-level citation verification).

A "claim" = one answer sentence. A claim is SUPPORTED if an NLI model says its cited chunk
entails it (P(entailment) >= threshold). Uncited claims are counted as unsupported.
"""
from __future__ import annotations

import re

from .config import INSUFFICIENT

ID_RE = re.compile(r"Doc\d+_Chunk\d+")
BRACKET_RE = re.compile(r"\[([^\[\]]*?Doc\d+_Chunk\d+[^\[\]]*?)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def extract_citations(text: str) -> list[str]:
    seen = []
    for grp in BRACKET_RE.findall(text or ""):
        for cid in ID_RE.findall(grp):
            if cid not in seen:
                seen.append(cid)
    return seen


def is_insufficient(text: str) -> bool:
    return (text or "").strip().lower().startswith(INSUFFICIENT.split(":")[0].lower())


def sanitize(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Drop citation IDs that were not in the retrieved context (hallucinated IDs)."""
    invalid = []

    def fix(m):
        ids = ID_RE.findall(m.group(1))
        keep = [i for i in ids if i in allowed]
        invalid.extend(i for i in ids if i not in allowed)
        return "[" + ", ".join(keep) + "]" if keep else ""
    return re.sub(r"\s+([.,;])", r"\1", BRACKET_RE.sub(fix, text)).strip(), invalid


def split_claims(answer: str) -> list[dict]:
    """-> [{'claim': text without brackets, 'citations': [ids]}].  Handles 'x [Doc1_Chunk2].' and 'x. [Doc1_Chunk2]'."""
    text = re.sub(r"([.!?])\s*(\[[^\]]*Doc\d+_Chunk\d+[^\]]*\])", r" \2\1", answer.strip())
    claims = []
    for s in _SENT_SPLIT.split(text):
        cites = extract_citations(s)
        plain = BRACKET_RE.sub("", s).strip()
        plain = re.sub(r"\s+([.,;!?])", r"\1", plain)
        if len(plain.split()) >= 3:
            claims.append({"claim": plain, "citations": cites})
    return claims


class ClaimVerifier:
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small", device: str | None = None,
                 threshold: float = 0.5):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = labels.get("entailment", 1)
        self.threshold = threshold

    def entail_prob(self, premises: list[str], hypotheses: list[str]) -> list[float]:
        if not premises:
            return []
        enc = self.tok(premises, hypotheses, truncation="only_first", max_length=512, padding=True,
                       return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[:, self.entail_idx]
        return probs.tolist()

    @staticmethod
    def _windows(text: str) -> list[str]:
        """Sentences plus adjacent-sentence pairs. Small NLI models fail on long premises
        (a ~100-word chunk scored 0.004 for a claim one of its sentences entails at 0.99),
        so each claim is scored against short spans and the best span counts."""
        sents = [x for x in _SENT_SPLIT.split(text) if x.strip()] or [text]
        return sents + [sents[i] + " " + sents[i + 1] for i in range(len(sents) - 1)]

    def support(self, claim: str, texts: list[str]) -> float:
        spans = [w for t in texts for w in self._windows(t)]
        return max(self.entail_prob(spans, [claim] * len(spans)), default=0.0)

    def verify(self, answer: str, chunks_by_id: dict[str, dict]) -> dict:
        claims = split_claims(answer)
        for c in claims:
            cited = [chunks_by_id[i]["text"] for i in c["citations"] if i in chunks_by_id]
            c["cited_support"] = self.support(c["claim"], cited)
            c["any_support"] = self.support(c["claim"], [ch["text"] for ch in chunks_by_id.values()])
            c["supported"] = c["cited_support"] >= self.threshold
            c["grounded"] = c["any_support"] >= self.threshold
        n = len(claims)
        return {"claims": claims,
                "n_claims": n,
                "supported_frac": sum(c["supported"] for c in claims) / n if n else 0.0,   # citation-faithfulness
                "grounded_frac": sum(c["grounded"] for c in claims) / n if n else 0.0,     # context-faithfulness
                "unverified_claims": [c["claim"] for c in claims if not c["grounded"]]}
