"""
Indexing + retrieval.

Dense : bge-small-en-v1.5 embeddings (L2-normalised) in a FAISS IndexFlatIP -> inner product = cosine
Sparse: BM25 (rank_bm25) over lower-cased word tokens
Hybrid: Reciprocal Rank Fusion  score(d) = sum_r 1 / (rrf_k + rank_r(d))      (bonus: BM25 + Dense)

The insufficient-evidence threshold always uses the DENSE cosine of the best chunk, because
RRF scores are rank-based and carry no notion of "how relevant".

    python -m phase2_rag.retriever --build        # build artifacts/faiss.index + bm25.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

from .config import ARTIFACTS, RAGConfig
from .ingest import load_chunks

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to in on for and or is are was were be been with by at as from that this it its "
            "what which who how when why do does did can could should would i my me you your".split())


def bm25_tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class Embedder:
    def __init__(self, model_name: str, query_instruction: str = ""):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.qi = query_instruction

    def docs(self, texts, batch_size=64):
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200, convert_to_numpy=True).astype("float32")

    def query(self, q: str):
        return self.docs([self.qi + q])


def build_index(cfg: RAGConfig, chunks: list[dict] | None = None, out_dir: Path = ARTIFACTS, embedder=None):
    import faiss
    from rank_bm25 import BM25Okapi
    chunks = chunks if chunks is not None else load_chunks(out_dir / "chunks.jsonl")
    embedder = embedder or Embedder(cfg.embed_model, cfg.query_instruction)
    vecs = embedder.docs([c["embed_text"] for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump(BM25Okapi([bm25_tokens(c["embed_text"]) for c in chunks]), f)
    (out_dir / "index_meta.json").write_text(json.dumps(
        dict(embed_model=cfg.embed_model, n_chunks=len(chunks), dim=int(vecs.shape[1]),
             chunk_words=cfg.chunk_words, overlap_words=cfg.overlap_words), indent=2))
    print(f"Indexed {len(chunks)} chunks (dim {vecs.shape[1]}) -> {out_dir}")


class Retriever:
    def __init__(self, cfg: RAGConfig, art_dir: Path = ARTIFACTS, embedder=None):
        import faiss
        self.cfg = cfg
        self.chunks = load_chunks(art_dir / "chunks.jsonl")
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.index = faiss.read_index(str(art_dir / "faiss.index"))
        with open(art_dir / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.embedder = embedder or Embedder(cfg.embed_model, cfg.query_instruction)

    # ---- individual retrievers ---------------------------------------------
    def dense(self, query: str, k: int):
        sims, idx = self.index.search(self.embedder.query(query), k)
        return [(int(i), float(s)) for i, s in zip(idx[0], sims[0]) if i >= 0]

    def sparse(self, query: str, k: int):
        scores = self.bm25.get_scores(bm25_tokens(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    # ---- public API ----------------------------------------------------------
    def _rerank(self, query: str, ids: list[int]) -> list[tuple[int, float]]:
        """Cross-encoder reads query and chunk TOGETHER (full attention between them), so it judges
        relevance better than the bi-encoder's separate embeddings, at the cost of one forward pass per pair."""
        if getattr(self, "reranker", None) is None:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(getattr(self.cfg, "rerank_model", "BAAI/bge-reranker-base"), max_length=512)
        scores = self.reranker.predict([(query, self.chunks[i]["embed_text"]) for i in ids])
        return sorted(zip(ids, map(float, scores)), key=lambda x: -x[1])

    def retrieve(self, query: str, k: int | None = None, mode: str | None = None, rerank: bool | None = None) -> dict:
        """Returns {'chunks': [chunk + scores], 'max_dense_sim': float}."""
        k, mode = k or self.cfg.top_k, mode or self.cfg.retrieval_mode
        rerank = getattr(self.cfg, "rerank", False) if rerank is None else rerank  # getattr: works with older config.py
        n = max(k, getattr(self.cfg, "rerank_pool", 20)) if rerank else k   # candidates before (optional) reranking
        pool = max(n * 5, 20)
        dense = self.dense(query, pool)
        dense_sim = {i: s for i, s in dense}
        if mode == "dense":
            ranked = [i for i, _ in dense[:n]]
        elif mode == "bm25":
            ranked = [i for i, _ in self.sparse(query, n)]
        else:  # hybrid RRF
            fused: dict[int, float] = {}
            for ranking in ([i for i, _ in dense], [i for i, _ in self.sparse(query, pool)]):
                for r, i in enumerate(ranking, start=1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.cfg.rrf_k + r)
            ranked = [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[:n]]
        rr_score = {}
        if rerank:
            reranked = self._rerank(query, ranked)[:k]
            ranked, rr_score = [i for i, _ in reranked], dict(reranked)
        # dense cosine for every returned chunk (needed for thresholding + display)
        missing = [i for i in ranked if i not in dense_sim]
        if missing:
            q = self.embedder.query(query)[0]
            for i in missing:
                dense_sim[i] = float(self.index.reconstruct(i) @ q)
        out = [dict(self.chunks[i], rank=r, dense_sim=round(dense_sim[i], 4),
                    **({"rerank_score": round(rr_score[i], 4)} if rerank else {}))
               for r, i in enumerate(ranked, start=1)]
        # threshold still uses the best dense cosine: reranker scores are unbounded logits, not comparable across queries
        return {"chunks": out, "max_dense_sim": max((dense[0][1] if dense else 0.0), 0.0)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", default=None)
    a = ap.parse_args()
    cfg = RAGConfig()
    if a.build:
        build_index(cfg)
    if a.query:
        res = Retriever(cfg).retrieve(a.query)
        print(f"max dense sim = {res['max_dense_sim']:.3f}")
        for c in res["chunks"]:
            print(f"[{c['chunk_id']}] sim={c['dense_sim']:.3f} {c['title']} > {c['section']}: {c['text'][:120]}...")
