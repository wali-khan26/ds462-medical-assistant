"""
Resolve each answerable question's ground-truth chunk IDs for the CURRENT chunking.

Gold evidence is stored as (gold_doc, gold_keywords) rather than fixed chunk IDs, so the benchmark
stays valid when the chunk size changes (needed for the chunking ablation). A chunk is gold if it
belongs to gold_doc and contains ALL keywords; if no chunk does, the best-covering chunk is used and
the item is flagged for manual review.  `gold_chunks_override` in benchmark.json always wins.

    python -m phase2_rag.eval.resolve_gold
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..config import ARTIFACTS, BENCHMARK
from ..ingest import load_chunks


def norm(t: str) -> str:
    t = t.lower().replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"\s+", " ", t)


def resolve(chunks: list[dict], bench_path: Path = BENCHMARK, verbose=True) -> list[dict]:
    items = json.loads(Path(bench_path).read_text())["items"]
    by_slug: dict[str, list[dict]] = {}
    for c in chunks:
        by_slug.setdefault(c["slug"], []).append(c)
    flagged = 0
    for it in items:
        if it["type"] != "answerable":
            it["gold_chunks"] = []
            continue
        if it.get("gold_chunks_override"):
            it["gold_chunks"], it["gold_status"] = it["gold_chunks_override"], "manual"
            continue
        cands = by_slug.get(it["gold_doc"], [])
        kws = [norm(k) for k in it["gold_keywords"]]
        scored = [(sum(k in norm(c["text"]) for k in kws) / len(kws), c["chunk_id"]) for c in cands]
        full = [cid for s, cid in scored if s == 1.0]
        if full:
            it["gold_chunks"], it["gold_status"] = full, "exact"
        elif scored:
            best = max(scored)
            it["gold_chunks"], it["gold_status"] = [best[1]], f"partial({best[0]:.2f})"
            flagged += 1
        else:
            it["gold_chunks"], it["gold_status"] = [], "doc_missing"
            flagged += 1
        if verbose and it["gold_status"] != "exact":
            print(f"  ! {it['id']} {it['gold_status']:<14} {it['question']}")
    if verbose:
        n = sum(i["type"] == "answerable" for i in items)
        print(f"Resolved gold chunks for {n} answerable questions ({flagged} need manual review).")
    return items


if __name__ == "__main__":
    items = resolve(load_chunks())
    out = ARTIFACTS / "benchmark_resolved.json"
    out.write_text(json.dumps(items, indent=1))
    print(f"-> {out}")
