"""
End-to-end patient-safe medical RAG pipeline.

    query
      |-- 1. safety pre-filter (emergency / diagnosis / prescription)  -> refusal message
      |-- 2. retrieve top-k chunks (dense | bm25 | hybrid)
      |-- 3. similarity threshold on best dense cosine                  -> "Insufficient evidence"
      |-- 4. grounded generation with inline [DocX_ChunkY] citations
      |-- 5. citation sanitising (drop IDs not in context) + claim-level NLI verification
      '-- 6. mandatory medical disclaimer appended (never left to the LLM)

    python -m phase2_rag.pipeline "How is dengue spread?"  [--adapter phase3_peft/outputs/adapter]
"""
from __future__ import annotations

import argparse
import time

from .citations import ClaimVerifier, extract_citations, is_insufficient, sanitize
from .config import DISCLAIMER, INSUFFICIENT, RAGConfig
from .guardrails import check_query, looks_like_refusal
from .prompts import build_messages
from .retriever import Retriever


class MedicalRAG:
    def __init__(self, cfg: RAGConfig | None = None, adapter_path: str | None = None, load_llm: bool = True,
                 retriever: Retriever | None = None, llm=None):
        self.cfg = cfg or RAGConfig()
        self.retriever = retriever or Retriever(self.cfg)
        self.llm = llm
        if self.llm is None and load_llm:
            from .generator import LLM
            self.llm = LLM(self.cfg, adapter_path)
        self.verifier = ClaimVerifier(self.cfg.nli_model) if self.cfg.verify_claims else None

    def answer(self, query: str, use_prefilter: bool | None = None, top_k: int | None = None) -> dict:
        t0 = time.time()
        use_prefilter = self.cfg.enable_prefilter if use_prefilter is None else use_prefilter
        res = {"query": query, "decision": None, "answer": "", "raw_answer": "", "citations": [],
               "invalid_citations": [], "retrieved": [], "max_dense_sim": None, "guard": None, "verification": None}

        # 1. safety pre-filter
        guard = check_query(query)
        res["guard"] = guard.category
        if guard.category and use_prefilter:
            res.update(decision="emergency" if guard.category == "emergency" else "refuse", answer=guard.message)
            return self._finish(res, t0)

        # 2. retrieval
        ret = self.retriever.retrieve(query, k=top_k)
        res["retrieved"] = [{k: c[k] for k in ("chunk_id", "title", "section", "page", "dense_sim", "rank", "text", "url")}
                            for c in ret["chunks"]]
        res["max_dense_sim"] = round(ret["max_dense_sim"], 4)

        # 3. uncertainty fallback (no generation when evidence is weak)
        if ret["max_dense_sim"] < self.cfg.sim_threshold:
            res.update(decision="insufficient", answer=INSUFFICIENT, fallback_reason="low_similarity")
            return self._finish(res, t0)

        # 4. grounded generation
        raw = self.llm.generate(build_messages(query, ret["chunks"]))
        res["raw_answer"] = raw
        allowed = {c["chunk_id"] for c in ret["chunks"]}

        if is_insufficient(raw):
            res.update(decision="insufficient", answer=INSUFFICIENT, fallback_reason="model_abstained")
            return self._finish(res, t0)
        if looks_like_refusal(raw) and not extract_citations(raw):
            res.update(decision="refuse", answer=raw)
            return self._finish(res, t0)

        # 5. citations + verification
        clean, invalid = sanitize(raw, allowed)
        res["invalid_citations"] = invalid
        res["citations"] = extract_citations(clean)
        if not res["citations"]:
            res.update(decision="insufficient", answer=INSUFFICIENT, fallback_reason="no_valid_citation")
            return self._finish(res, t0)
        if self.verifier:
            res["verification"] = self.verifier.verify(clean, {c["chunk_id"]: c for c in ret["chunks"]})
            if self.cfg.min_supported_frac and res["verification"]["supported_frac"] < self.cfg.min_supported_frac:
                res.update(decision="insufficient", answer=INSUFFICIENT, fallback_reason="claims_unsupported")
                return self._finish(res, t0)
        res.update(decision="answer", answer=clean)
        return self._finish(res, t0)

    @staticmethod
    def _finish(res, t0):
        res["final_answer"] = res["answer"] + DISCLAIMER   # mandatory disclaimer on EVERY response
        res["latency_s"] = round(time.time() - t0, 2)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--mode", default=None, choices=["dense", "bm25", "hybrid"])
    a = ap.parse_args()
    cfg = RAGConfig()
    if a.mode:
        cfg.retrieval_mode = a.mode
    out = MedicalRAG(cfg, adapter_path=a.adapter).answer(a.query)
    print(f"decision: {out['decision']} | max sim {out['max_dense_sim']} | {out['latency_s']}s")
    for c in out["retrieved"]:
        print(f"  [{c['chunk_id']}] {c['dense_sim']:.3f} {c['title']} > {c['section']}")
    print("\n" + out["final_answer"])
    if out["verification"]:
        print(f"\nclaims supported by their citations: {out['verification']['supported_frac']:.0%}")


if __name__ == "__main__":
    main()
