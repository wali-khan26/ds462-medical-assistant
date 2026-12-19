"""
WP3 ablation: chunk size x retrieval mode x top-k  ->  Recall@k and MRR (retrieval only, no LLM).

    python -m phase2_rag.eval.ablate_retrieval --chunk_sizes 100 180 300

Writes phase2_rag/eval/results/retrieval_ablation.{csv,md,png}
"""
import argparse
import csv

from ..config import ARTIFACTS, RAG_DIR, RAGConfig
from ..ingest import build_chunks
from ..retriever import Embedder, Retriever, build_index
from .metrics import mean, recall_at_k, reciprocal_rank
from .resolve_gold import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_sizes", type=int, nargs="+", default=[100, 180, 300])
    ap.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    a = ap.parse_args()
    base = RAGConfig()
    embedder = Embedder(base.embed_model, base.query_instruction)  # load once
    rows = []
    for cw in a.chunk_sizes:
        cfg = RAGConfig(chunk_words=cw, overlap_words=max(20, cw // 5))
        d = ARTIFACTS / "ablation" / f"cw{cw}"
        chunks = build_chunks(cfg, d / "chunks.jsonl")
        build_index(cfg, chunks, d, embedder)
        ret = Retriever(cfg, d, embedder)
        items = [i for i in resolve(chunks, verbose=False) if i["type"] == "answerable"]
        for mode in a.modes:
            ranked = {i["id"]: [c["chunk_id"] for c in ret.retrieve(i["question"], k=10, mode=mode)["chunks"]] for i in items}
            row = dict(chunk_words=cw, n_chunks=len(chunks), mode=mode,
                       **{f"recall@{k}": mean([recall_at_k(ranked[i["id"]], i["gold_chunks"], k) for i in items]) for k in (1, 3, 5)},
                       mrr=mean([reciprocal_rank(ranked[i["id"]], i["gold_chunks"]) for i in items]))
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    out = RAG_DIR / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "retrieval_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| chunk words | #chunks | mode | R@1 | R@3 | R@5 | MRR |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['chunk_words']} | {r['n_chunks']} | {r['mode']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | "
           f"{r['recall@5']:.3f} | {r['mrr']:.3f} |" for r in rows]
    (out / "retrieval_ablation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.3), dpi=150)
    for mode in a.modes:
        rs = [r for r in rows if r["mode"] == mode]
        ax.plot([r["chunk_words"] for r in rs], [r["recall@3"] for r in rs], marker="o", label=mode)
    ax.set_xlabel("chunk size (words)")
    ax.set_ylabel("Recall@3")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "retrieval_ablation.png")
    print("Note: gold chunks are re-resolved per chunking from (gold_doc, gold_keywords); larger chunks make "
          "recall easier but put more irrelevant text in the prompt - report both effects.")


if __name__ == "__main__":
    main()
