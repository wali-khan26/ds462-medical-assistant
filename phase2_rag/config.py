"""Central configuration for the Phase 2 RAG pipeline (and reused by Phase 3)."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = ROOT / "phase2_rag"
RAW_DIR = ROOT / "data" / "raw"            # downloaded HTML/PDF files
ARTIFACTS = RAG_DIR / "artifacts"          # chunks.jsonl, faiss.index, bm25.pkl, meta.json
MANIFEST = RAG_DIR / "corpus_manifest.json"
BENCHMARK = RAG_DIR / "eval" / "benchmark.json"

INSUFFICIENT = "Insufficient evidence: the provided health guidance does not answer this question."

DISCLAIMER = ("\n\n---\n*Medical disclaimer: this is general health information from public WHO guidance, "
              "not a diagnosis or treatment plan. Please consult a qualified healthcare professional about "
              "your own situation. In an emergency, call your local emergency number (1122 in Pakistan).*")


@dataclass
class RAGConfig:
    # --- chunking -----------------------------------------------------------
    chunk_words: int = 180          # ~240 subword tokens; well under bge's 512-token limit
    overlap_words: int = 40         # sentence-level overlap carried into the next chunk

    # --- retrieval ----------------------------------------------------------
    embed_model: str = "BAAI/bge-small-en-v1.5"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    top_k: int = 4
    retrieval_mode: str = "hybrid"  # dense | bm25 | hybrid  (hybrid = Reciprocal Rank Fusion)
    rrf_k: int = 60
    # fallback: if the best DENSE cosine similarity < threshold -> "Insufficient evidence".
    # 0.60 is a starting point; run `python -m phase2_rag.eval.calibrate_threshold` to tune it.
    sim_threshold: float = 0.60
    # optional cross-encoder reranking: take `rerank_pool` candidates, rescore (query, chunk) pairs, keep top_k
    rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_pool: int = 20

    # --- generation ---------------------------------------------------------
    llm: str = "Qwen/Qwen2.5-1.5B-Instruct"
    load_in_4bit: bool = False      # 1.5B in fp16 fits a T4; set True for 3B models
    max_new_tokens: int = 256
    adapter_path: str | None = None # Phase 3 LoRA adapter directory

    # --- guardrails / verification -----------------------------------------
    enable_prefilter: bool = True   # rule-based refusal of diagnosis / prescription / emergency
    verify_claims: bool = True      # claim-level citation verification (NLI)
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    min_supported_frac: float = 0.0 # >0 -> replace answer with fallback if too few claims are supported
    extra: dict = field(default_factory=dict)
