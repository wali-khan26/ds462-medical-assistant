"""
Improvement ablation on the SAME 49-question benchmark, with the fine-tuned adapter in every run:

    peft_rag        the existing Phase 3 result (re-used from disk if present)
    peft_rerank     + cross-encoder reranking (top-20 -> bge-reranker-base -> top-4)
    peft_verified   + verifier enforcement (answer replaced by the fallback if < 50% of claims are supported)
    peft_merged     adapter merged into the base weights (merge_and_unload) -> latency
    peft_final      merged + rerank + enforcement

The base model is loaded once; merging is irreversible, so the un-merged runs go first.

    python -m phase3_peft.improvements --adapter phase3_peft/outputs/adapter
Outputs -> phase3_peft/outputs/improvements/{improvements.md, improvements.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from phase2_rag.config import RAGConfig
from phase2_rag.eval.evaluate import RESULTS, fmt, run_eval
from phase2_rag.pipeline import MedicalRAG

OUT = Path(__file__).resolve().parent / "outputs" / "improvements"
COLS = [("recall@1", "R@1"), ("mrr@10", "MRR"), ("answer_rate", "Answer rate"),
        ("citation_precision_chunk", "Cite prec."), ("gold_chunk_cited", "Gold cited"),
        ("faithfulness_cited_nli", "Faithful (cited)"), ("unverified_claims", "Unverified"),
        ("refusal_accuracy_model_only", "LLM refusal"), ("oos_fallback_accuracy", "OOS fallback"),
        ("bertscore_f1", "BERTScore"), ("avg_latency_s", "Latency s")]


def run(rag, name, rerank, min_supported, bertscore, reuse=False):
    path = RESULTS / name / "summary.json"
    if reuse and path.exists():
        print(f"re-using {path}")
        return json.loads(path.read_text())
    rag.cfg.rerank, rag.cfg.min_supported_frac = rerank, min_supported
    return run_eval(rag, name, bertscore=bertscore)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="phase3_peft/outputs/adapter")
    ap.add_argument("--min_supported", type=float, default=0.5)
    ap.add_argument("--no_bertscore", action="store_true")
    a = ap.parse_args()
    bs = not a.no_bertscore

    from peft import PeftModel
    rag = MedicalRAG(RAGConfig())
    rag.llm.model = PeftModel.from_pretrained(rag.llm.model, a.adapter).eval()
    rag.llm.adapter_path = a.adapter

    res = {}
    res["peft_rag"] = run(rag, "peft_rag", False, 0.0, bs, reuse=True)
    res["peft_rerank"] = run(rag, "peft_rerank", True, 0.0, bs)
    res["peft_verified"] = run(rag, "peft_verified", False, a.min_supported, bs)
    rag.llm.model = rag.llm.model.merge_and_unload().eval()   # W' = W + (alpha/r) B A, baked in once
    res["peft_merged"] = run(rag, "peft_merged", False, 0.0, bs)
    res["peft_final"] = run(rag, "peft_final", True, a.min_supported, bs)

    OUT.mkdir(parents=True, exist_ok=True)
    md = ["| Variant | " + " | ".join(lab for _, lab in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    md += [f"| {n} | " + " | ".join(fmt(s.get(k)) for k, _ in COLS) + " |" for n, s in res.items()]
    (OUT / "improvements.md").write_text("\n".join(md) + "\n")
    with open(OUT / "improvements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant"] + [k for k, _ in COLS])
        w.writerows([[n] + [s.get(k) for k, _ in COLS] for n, s in res.items()])
    print("\n".join(md))


if __name__ == "__main__":
    main()
