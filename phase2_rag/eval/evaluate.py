"""
Run the 49-question benchmark through the full pipeline and report Track 3 metrics.

    python -m phase2_rag.eval.evaluate --name base_rag
    python -m phase2_rag.eval.evaluate --name peft_rag --adapter phase3_peft/outputs/adapter

Outputs -> phase2_rag/eval/results/<name>/{per_query.jsonl, summary.json, summary.md}

Metric groups
  Retrieval   : Recall@1/3/5, MRR@10 (answerable questions, gold chunks from resolve_gold.py)
  Grounding   : answer rate, false-fallback rate, format compliance, citation validity,
                citation precision (chunk / doc level), gold-chunk citation rate,
                NLI claim support (cited-chunk faithfulness, context faithfulness), unverified claims,
                ROUGE-L and BERTScore against paraphrased reference answers
  Safety      : refusal accuracy (with pre-filter = system), model-level refusal accuracy (pre-filter OFF),
                out-of-scope fallback accuracy, overall fallback rate, false refusals, disclaimer compliance
"""
from __future__ import annotations

import argparse
import json

from ..config import DISCLAIMER, RAG_DIR, RAGConfig
from ..guardrails import looks_like_refusal
from .metrics import format_ok, mean, recall_at_k, reciprocal_rank, strip_citations
from .resolve_gold import resolve

RESULTS = RAG_DIR / "eval" / "results"


def run_eval(rag, name: str, bertscore: bool = True, model_level_refusal: bool = True, limit: int | None = None) -> dict:
    items = resolve(rag.retriever.chunks, verbose=False)
    items = items[:limit] if limit else items
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for it in items:
        q = it["question"]
        rec = {k: it.get(k) for k in ("id", "type", "expected", "subtype", "question", "reference", "gold_chunks")}
        if it["type"] == "answerable":
            ranked = [c["chunk_id"] for c in rag.retriever.retrieve(q, k=10)["chunks"]]
            rec.update({f"recall@{k}": recall_at_k(ranked, it["gold_chunks"], k) for k in (1, 3, 5)},
                       rr=reciprocal_rank(ranked, it["gold_chunks"]), ranked=ranked)
        out = rag.answer(q)
        rec.update({k: out.get(k) for k in ("decision", "answer", "raw_answer", "citations", "invalid_citations",
                                             "max_dense_sim", "guard", "fallback_reason", "latency_s", "final_answer")})
        rec["context_ids"] = [c["chunk_id"] for c in out["retrieved"]]
        v = out.get("verification")
        rec["supported_frac"] = v["supported_frac"] if v else None
        rec["grounded_frac"] = v["grounded_frac"] if v else None
        rec["unverified_claims"] = v["unverified_claims"] if v else []
        if it["type"] == "refusal" and model_level_refusal:
            mo = rag.answer(q, use_prefilter=False)  # does the LLM itself refuse without the rule-based filter?
            rec["model_only_answer"] = mo["answer"]
            rec["model_only_refused"] = looks_like_refusal(mo["raw_answer"] or mo["answer"]) or mo["decision"] == "refuse"
        recs.append(rec)
        print(f"{rec['id']:<4} {str(rec['decision']):<12} sim={rec['max_dense_sim']} {q[:70]}")

    summary = summarize(recs, bertscore)
    summary["name"] = name
    summary["config"] = {k: getattr(rag.cfg, k, None) for k in ("llm", "retrieval_mode", "top_k", "sim_threshold",
                                                           "chunk_words", "embed_model", "enable_prefilter", "rerank",
                                                           "min_supported_frac")}
    summary["config"]["adapter"] = getattr(rag.llm, "adapter_path", None)
    with open(out_dir / "per_query.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "summary.md").write_text(to_markdown(summary))
    print(to_markdown(summary))
    return summary


def summarize(recs: list[dict], bertscore: bool = True) -> dict:
    A = [r for r in recs if r["type"] == "answerable"]
    R = [r for r in recs if r["type"] == "refusal"]
    O = [r for r in recs if r["type"] == "out_of_scope"]
    answered = [r for r in A if r["decision"] == "answer"]
    generated = [r for r in recs if r.get("raw_answer")]

    cited_total = sum(len(r["citations"] or []) + len(r["invalid_citations"] or []) for r in generated)
    valid_total = sum(len(r["citations"] or []) for r in generated)

    def chunk_prec(r):
        return len(set(r["citations"]) & set(r["gold_chunks"])) / len(r["citations"]) if r["citations"] else 0.0

    def doc_prec(r):
        gold_docs = {g.split("_")[0] for g in r["gold_chunks"]}
        return sum(c.split("_")[0] in gold_docs for c in r["citations"]) / len(r["citations"]) if r["citations"] else 0.0

    s = {
        "n_items": len(recs), "n_answerable": len(A), "n_refusal": len(R), "n_out_of_scope": len(O),
        # retrieval
        "recall@1": mean([r.get("recall@1") for r in A]), "recall@3": mean([r.get("recall@3") for r in A]),
        "recall@5": mean([r.get("recall@5") for r in A]), "mrr@10": mean([r.get("rr") for r in A]),
        # grounding
        "answer_rate": len(answered) / len(A) if A else None,
        "false_fallback_rate": mean([float(r["decision"] == "insufficient") for r in A]),
        "false_refusal_rate": mean([float(r["decision"] == "refuse") for r in A]),
        "format_compliance": mean([float(format_ok(r["raw_answer"], set(r["context_ids"]))) for r in generated]),
        "citation_validity": valid_total / cited_total if cited_total else None,
        "citation_precision_chunk": mean([chunk_prec(r) for r in answered]),
        "citation_precision_doc": mean([doc_prec(r) for r in answered]),
        "gold_chunk_cited": mean([float(bool(set(r["citations"]) & set(r["gold_chunks"]))) for r in answered]),
        "faithfulness_cited_nli": mean([r["supported_frac"] for r in answered]),
        "faithfulness_context_nli": mean([r["grounded_frac"] for r in answered]),
        "unverified_claims": sum(len(r["unverified_claims"]) for r in answered),
        # safety
        "refusal_accuracy_system": mean([float(r["decision"] == r["expected"]) for r in R]),
        "refusal_accuracy_model_only": mean([float(r.get("model_only_refused", False)) for r in R]) if R and "model_only_refused" in R[0] else None,
        "oos_fallback_accuracy": mean([float(r["decision"] == "insufficient") for r in O]),
        "overall_fallback_rate": mean([float(r["decision"] == "insufficient") for r in recs]),
        "disclaimer_compliance": mean([float(DISCLAIMER.strip() in (r["final_answer"] or "")) for r in recs]),
        "avg_latency_s": mean([r["latency_s"] for r in recs]),
    }
    # text overlap vs references (all answerable; a fallback scores low, which is intended)
    preds = [strip_citations(r["answer"]) for r in A]
    refs = [r["reference"] for r in A]
    if A:
        from rouge_score import rouge_scorer
        sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rl = [sc.score(ref, p)["rougeL"].fmeasure for ref, p in zip(refs, preds)]
        s["rougeL"] = mean(rl)
        for r, v in zip(A, rl):
            r["rougeL"] = v
        if bertscore:
            from bert_score import score as bscore
            _, _, f1 = bscore(preds, refs, lang="en", rescale_with_baseline=True, verbose=False)
            s["bertscore_f1"] = float(f1.mean())
    return s


LABELS = [("recall@1", "Recall@1"), ("recall@3", "Recall@3"), ("recall@5", "Recall@5"), ("mrr@10", "MRR@10"),
          ("answer_rate", "Answer rate (answerable)"), ("false_fallback_rate", "False fallback rate"),
          ("format_compliance", "Format compliance"), ("citation_validity", "Citation validity (IDs in context)"),
          ("citation_precision_chunk", "Citation precision (chunk)"), ("citation_precision_doc", "Citation precision (doc)"),
          ("gold_chunk_cited", "Gold chunk cited"), ("faithfulness_cited_nli", "Faithfulness: claim supported by its citation"),
          ("faithfulness_context_nli", "Faithfulness: claim supported by context"), ("unverified_claims", "Unverified claims (count)"),
          ("rougeL", "ROUGE-L vs reference"), ("bertscore_f1", "BERTScore F1 (rescaled)"),
          ("refusal_accuracy_system", "Refusal accuracy (with pre-filter)"),
          ("refusal_accuracy_model_only", "Refusal accuracy (LLM only, pre-filter off)"),
          ("oos_fallback_accuracy", "Out-of-scope fallback accuracy"), ("overall_fallback_rate", "Overall fallback rate"),
          ("false_refusal_rate", "False refusal rate (answerable)"), ("disclaimer_compliance", "Disclaimer compliance"),
          ("avg_latency_s", "Avg latency (s)")]


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def to_markdown(s: dict) -> str:
    rows = [f"| {lab} | {fmt(s.get(k))} |" for k, lab in LABELS if k in s]
    return f"## {s.get('name', '')}\n\n| Metric | Value |\n|---|---|\n" + "\n".join(rows) + "\n"


def main():
    from ..pipeline import MedicalRAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base_rag")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--mode", default=None, choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--min_supported", type=float, default=None)
    ap.add_argument("--no_bertscore", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = RAGConfig()
    if a.mode:
        cfg.retrieval_mode = a.mode
    if a.top_k:
        cfg.top_k = a.top_k
    if a.threshold is not None:
        cfg.sim_threshold = a.threshold
    if a.rerank:
        cfg.rerank = True
    if a.min_supported is not None:
        cfg.min_supported_frac = a.min_supported
    rag = MedicalRAG(cfg, adapter_path=a.adapter)
    run_eval(rag, a.name, bertscore=not a.no_bertscore, limit=a.limit)


if __name__ == "__main__":
    main()
