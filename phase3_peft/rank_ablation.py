"""
LoRA rank ablation (WP3): evaluate several trained adapters on the same benchmark with one base model.

Train first (each ~20 min on a T4; alpha/r kept at 2 so the update scale is comparable):
    python -m phase3_peft.train_qlora --r 8  --alpha 16 --out_dir phase3_peft/outputs/adapter_r8
    python -m phase3_peft.train_qlora --r 32 --alpha 64 --out_dir phase3_peft/outputs/adapter_r32
Then:
    python -m phase3_peft.rank_ablation \
        --adapters phase3_peft/outputs/adapter_r8 phase3_peft/outputs/adapter phase3_peft/outputs/adapter_r32 \
        --names r8 r16 r32
Outputs -> phase3_peft/outputs/rank_ablation/{rank_ablation.md, rank_ablation.csv, rank_ablation.png}
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from phase2_rag.config import RAGConfig
from phase2_rag.eval.evaluate import fmt, run_eval
from phase2_rag.pipeline import MedicalRAG

OUT = Path(__file__).resolve().parent / "outputs" / "rank_ablation"
HP = [("r", "r"), ("alpha", "alpha"), ("trainable_pct", "Trainable %"), ("best_eval_loss", "Val loss"),
      ("runtime_min", "Train min")]
MET = [("answer_rate", "Answer rate"), ("format_compliance", "Format"), ("citation_precision_chunk", "Cite prec."),
       ("faithfulness_cited_nli", "Faithful (cited)"), ("unverified_claims", "Unverified"),
       ("refusal_accuracy_model_only", "LLM refusal"), ("oos_fallback_accuracy", "OOS fallback"),
       ("bertscore_f1", "BERTScore")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--no_bertscore", action="store_true")
    a = ap.parse_args()
    assert len(a.adapters) == len(a.names)
    from peft import PeftModel

    rag = MedicalRAG(RAGConfig())
    base = rag.llm.model
    rows = []
    for path, name in zip(a.adapters, a.names):
        pm = PeftModel.from_pretrained(base, path).eval()
        rag.llm.model, rag.llm.adapter_path = pm, path
        s = run_eval(rag, f"rank_{name}", bertscore=not a.no_bertscore)
        hp = json.loads(Path(path, "hyperparams.json").read_text())
        rows.append({"name": name, **{k: hp.get(k) for k, _ in HP}, **{k: s.get(k) for k, _ in MET}})
        base = pm.unload()   # strip the LoRA layers -> clean base model for the next adapter

    OUT.mkdir(parents=True, exist_ok=True)
    cols = HP + MET
    md = ["| Adapter | " + " | ".join(lab for _, lab in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    md += [f"| {r['name']} | " + " | ".join(fmt(r[k]) for k, _ in cols) + " |" for r in rows]
    (OUT / "rank_ablation.md").write_text("\n".join(md) + "\n")
    with open(OUT / "rank_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.4, 3.3), dpi=150)
    for k, lab in [("faithfulness_cited_nli", "faithfulness"), ("citation_precision_chunk", "citation precision"),
                   ("refusal_accuracy_model_only", "LLM-only refusal")]:
        ax.plot([r["r"] for r in rows], [r[k] or 0 for r in rows], marker="o", label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks([r["r"] for r in rows], [str(r["r"]) for r in rows])
    ax.set_xlabel("LoRA rank r (alpha = 2r)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rank_ablation.png")


if __name__ == "__main__":
    main()
