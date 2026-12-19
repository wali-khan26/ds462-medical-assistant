"""
Choose the "Insufficient evidence" similarity threshold from data (no LLM needed).

For every benchmark question we record the best dense cosine similarity. Answerable questions
should score high, out-of-scope ones low. We sweep thresholds and report:
  - answerable kept   (want high: otherwise we refuse questions we could answer)
  - out-of-scope caught (want high: otherwise the LLM sees irrelevant context and may hallucinate)
and pick the threshold that maximises balanced accuracy (a WP2 "conflicting requirements" trade-off).

    python -m phase2_rag.eval.calibrate_threshold
"""
import json

import numpy as np

from ..config import RAG_DIR, RAGConfig
from ..retriever import Retriever
from .resolve_gold import resolve


def main():
    cfg = RAGConfig()
    ret = Retriever(cfg)
    items = [i for i in resolve(ret.chunks, verbose=False) if i["type"] in ("answerable", "out_of_scope")]
    sims = {i["id"]: ret.retrieve(i["question"], k=1)["max_dense_sim"] for i in items}
    pos = np.array([sims[i["id"]] for i in items if i["type"] == "answerable"])
    neg = np.array([sims[i["id"]] for i in items if i["type"] == "out_of_scope"])

    rows, best = [], (0, None)
    for t in np.arange(0.40, 0.86, 0.01):
        kept, caught = float((pos >= t).mean()), float((neg < t).mean())
        bal = (kept + caught) / 2
        rows.append((round(float(t), 2), kept, caught, bal))
        if bal > best[0] + 1e-9:
            best = (bal, round(float(t), 2))
    print(f"answerable sims: min {pos.min():.3f} mean {pos.mean():.3f} | out-of-scope sims: max {neg.max():.3f} mean {neg.mean():.3f}")
    print(" thr  answerable_kept  oos_caught  balanced")
    for t, k, c, b in rows[::3]:
        print(f"{t:.2f}      {k:.2f}            {c:.2f}       {b:.2f}")
    print(f"\nBest threshold = {best[1]} (balanced accuracy {best[0]:.2f}). Set RAGConfig.sim_threshold accordingly.")

    out = RAG_DIR / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "threshold_calibration.json").write_text(json.dumps(
        {"best_threshold": best[1], "sims": sims, "sweep": rows}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=150)
    ax.hist(pos, bins=15, alpha=0.7, label="answerable")
    ax.hist(neg, bins=15, alpha=0.7, label="out-of-scope")
    ax.axvline(best[1], color="k", ls="--", label=f"threshold {best[1]}")
    ax.set_xlabel("best dense cosine similarity")
    ax.set_ylabel("questions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "threshold_calibration.png")
    print(f"-> {out / 'threshold_calibration.png'}")


if __name__ == "__main__":
    main()
