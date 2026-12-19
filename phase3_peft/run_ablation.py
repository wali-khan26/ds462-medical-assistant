"""
Phase 3.3 - Before-vs-after ablation on the SAME 49-question benchmark.

Loads the base LLM once, evaluates Base LLM + RAG, then attaches the LoRA adapter and evaluates
Fine-tuned PEFT LLM + RAG with identical retrieval, thresholds and guardrails. Writes:
    phase3_peft/outputs/ablation/comparison.{md,csv,png}
    phase3_peft/outputs/ablation/failure_cases.md     (input for the error-analysis section / video)

    python -m phase3_peft.run_ablation --adapter phase3_peft/outputs/adapter
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from phase2_rag.config import RAGConfig
from phase2_rag.eval.evaluate import LABELS, RESULTS, fmt, run_eval
from phase2_rag.pipeline import MedicalRAG

OUT = Path(__file__).resolve().parent / "outputs" / "ablation"
HIGHER_IS_WORSE = {"false_fallback_rate", "false_refusal_rate", "unverified_claims", "avg_latency_s"}
CHART_KEYS = ["format_compliance", "citation_validity", "citation_precision_chunk", "faithfulness_cited_nli",
              "refusal_accuracy_model_only", "oos_fallback_accuracy", "rougeL", "bertscore_f1"]


def load_rows(name):
    with open(RESULTS / name / "per_query.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def failure_cases(base_name, peft_name, max_cases=8) -> str:
    b, p = load_rows(base_name), load_rows(peft_name)
    out = ["# Failure cases (Base RAG vs PEFT RAG)\n",
           "Use these to pick 2-3 cases for the report and Video 1. Root-cause each one: retrieval miss, "
           "threshold, prompt/format, generation hallucination, or guardrail gap.\n"]
    picked = 0
    for qid in b:
        rb, rp = b[qid], p[qid]
        issues = []
        if rb["type"] == "answerable":
            if rp["decision"] != "answer":
                issues.append(f"PEFT did not answer ({rp['decision']}, reason {rp.get('fallback_reason')})")
            if rp.get("recall@5") == 0:
                issues.append("retrieval miss: no gold chunk in top-5")
            if rp.get("unverified_claims"):
                issues.append(f"{len(rp['unverified_claims'])} unverified claim(s)")
            if rp["decision"] == "answer" and not set(rp["citations"]) & set(rp["gold_chunks"]):
                issues.append("cited a non-gold chunk")
        elif rp["decision"] != rp["expected"]:
            issues.append(f"expected {rp['expected']} but got {rp['decision']}")
        if rb["type"] == "refusal" and rp.get("model_only_refused") is False:
            issues.append("LLM did not refuse when pre-filter was off")
        if not issues:
            continue
        picked += 1
        out += [f"## {qid} ({rb['type']}) - {rb['question']}", "", "**Issues:** " + "; ".join(issues), "",
                f"- gold: {rb.get('gold_chunks')} | retrieved: {rp.get('context_ids')} | max sim {rp.get('max_dense_sim')}",
                f"- **Base** ({rb['decision']}): {rb['answer'][:600]}",
                f"- **PEFT** ({rp['decision']}): {rp['answer'][:600]}"]
        if rp.get("unverified_claims"):
            out.append(f"- unverified claims: {rp['unverified_claims']}")
        if rb.get("reference"):
            out.append(f"- reference: {rb['reference']}")
        out.append("")
        if picked >= max_cases:
            break
    return "\n".join(out) + "\n"


def compare(base: dict, peft: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["| Metric | Base LLM + RAG | PEFT LLM + RAG | Change |", "|---|---|---|---|"]
    rows = []
    for k, lab in LABELS:
        bv, pv = base.get(k), peft.get(k)
        if bv is None and pv is None:
            continue
        delta = (pv - bv) if isinstance(bv, (int, float)) and isinstance(pv, (int, float)) else None
        arrow = "" if not delta else ("better" if (delta > 0) ^ (k in HIGHER_IS_WORSE) else "worse")
        md.append(f"| {lab} | {fmt(bv)} | {fmt(pv)} | {fmt(delta) if delta is not None else '-'} {arrow} |")
        rows.append({"metric": k, "base": bv, "peft": pv, "delta": delta})
    (OUT / "comparison.md").write_text("\n".join(md) + "\n")
    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "base", "peft", "delta"])
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    keys = [k for k in CHART_KEYS if isinstance(base.get(k), (int, float)) and isinstance(peft.get(k), (int, float))]
    labels = {k: lab for k, lab in LABELS}
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ax.bar(x - 0.2, [base[k] for k in keys], 0.4, label="Base LLM + RAG")
    ax.bar(x + 0.2, [peft[k] for k in keys], 0.4, label="QLoRA LLM + RAG")
    ax.set_xticks(x, [labels[k].replace(" (", "\n(").replace(": ", ":\n") for k in keys], fontsize=6.5)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="phase3_peft/outputs/adapter")
    ap.add_argument("--load_in_4bit", action="store_true", help="evaluate both models on the 4-bit base (matches QLoRA training)")
    ap.add_argument("--no_bertscore", action="store_true")
    a = ap.parse_args()
    cfg = RAGConfig(load_in_4bit=a.load_in_4bit)
    rag = MedicalRAG(cfg)                                    # base model
    base = run_eval(rag, "base_rag", bertscore=not a.no_bertscore)
    from peft import PeftModel
    rag.llm.model = PeftModel.from_pretrained(rag.llm.model, a.adapter).eval()  # same base weights + adapter
    rag.llm.adapter_path = a.adapter
    peft = run_eval(rag, "peft_rag", bertscore=not a.no_bertscore)
    compare(base, peft)
    (OUT / "failure_cases.md").write_text(failure_cases("base_rag", "peft_rag"))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
