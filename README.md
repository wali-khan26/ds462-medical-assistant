# Patient-Safe Medical Q&A Assistant (DS462 Gen AI with LLMs, Track 3)

Wali Muhammad Khan, Muhammad Ammar, Asjad Rashid, Daim Bin Zakariya (GIK Institute). Report: [`report/DS462_Project_Report.pdf`](report/DS462_Project_Report.pdf)

An end-to-end Generative AI system for **general health guidance grounded in public WHO fact sheets**:

| Phase | What is built | Folder |
|---|---|---|
| 1. Foundations (20) | Encoder-only, Decoder-only and Encoder-Decoder Transformers written from scratch in PyTorch | `phase1_transformers/` |
| 2. Knowledge grounding (25) | Section-aware RAG with hybrid retrieval, inline `[DocX_ChunkY]` citations, similarity fallback, diagnosis/prescription refusal, mandatory disclaimer | `phase2_rag/` |
| 3. Model adaptation (20) | QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on a curated ~630-example instruction set, then a Base vs PEFT ablation on the same benchmark | `phase3_peft/` |
| Bonus (+10) | Hybrid BM25 + dense retrieval (RRF), Gradio UI, automated claim-level citation verification (NLI) | `phase2_rag/retriever.py`, `app.py`, `phase2_rag/citations.py` |

Everything runs on a free **Colab / Kaggle T4**. Each phase has a Colab runner notebook (`phaseX_colab.ipynb`).

---

## Repository layout

```
phase1_transformers/
  tokenizer.py        word-level tokenizer (from scratch)
  layers.py           embeddings, sinusoidal PE, scaled dot-product + multi-head attention, FFN,
                      Pre-LN residual blocks, padding / causal masks
  models.py           EncoderClassifier (BERT), DecoderLM (GPT), Seq2SeqTransformer (T5/BART)
  data.py             medical-abstract, LM and summarisation datasets (+ offline smoke data)
  train_encoder.py    topic / triage classification of medical abstracts (5 classes)
  train_decoder.py    next-token LM on clinical text
  train_seq2seq.py    paragraph -> one-sentence conclusion summariser
  tests/test_masks.py proofs that masks work (no look-ahead, padding invariance)
  outputs/<variant>/  loss_curve.png, history.csv, metrics.json, sanity_checks.md
phase2_rag/
  corpus_manifest.json  14 WHO fact sheets (+ optional PDF leaflets)
  download_corpus.py    -> data/raw/
  ingest.py             HTML/PDF parsing, cleaning, section-aware overlapping chunks with metadata
  retriever.py          bge-small-en-v1.5 + FAISS, BM25, Reciprocal Rank Fusion
  guardrails.py         emergency / diagnosis / prescription pre-filter
  prompts.py            grounded prompt template (shared with Phase 3)
  generator.py          open-weights LLM wrapper (+ LoRA adapter)
  citations.py          citation parsing/sanitising + NLI claim verification
  pipeline.py           MedicalRAG: the full answer() flow
  eval/benchmark.json   49 questions: 36 answerable, 7 refusal/emergency, 6 out-of-scope
  eval/*.py             gold resolution, metrics, evaluation, threshold calibration, retrieval ablation
phase3_peft/
  build_sft_dataset.py  LLM-assisted dataset (answer / insufficient / refusal) with filters + leakage control
  apply_review.py       applies the manual review of the validation split
  train_qlora.py        4-bit NF4 QLoRA with prompt-masked loss, logs r/alpha/trainable %/loss curves
  run_ablation.py       Base RAG vs PEFT RAG table + chart + failure cases
  improvements.py       + reranker, + verifier enforcement, merged adapter, combined
  rank_ablation.py      LoRA rank r = 8 / 16 / 32 comparison
  phase3_colab_executed.ipynb   our executed Phase 3 run (outputs kept as evidence)
app.py                  Gradio demo (toggle adapter, retrieval mode, k, threshold)
demo_colab.ipynb        one-click live demo on Colab (clone repo, restore index + adapter from Drive, launch app)
report/                 IEEE report (PDF) and its LaTeX source + figures
report/                 IEEE project report (PDF)
VIVA_NOTES.md           tensor shapes, masking, RAG failure modes, LoRA maths and "what-if" answers
```

## Quick start (Colab, T4 GPU)

```bash
pip install -r requirements.txt

# Phase 1 (~20 min)
python -m pytest phase1_transformers/tests -q
python -m phase1_transformers.train_encoder
python -m phase1_transformers.train_decoder
python -m phase1_transformers.train_seq2seq

# Phase 2 (~20 min)
python -m phase2_rag.download_corpus
python -m phase2_rag.ingest
python -m phase2_rag.retriever --build
python -m phase2_rag.eval.resolve_gold          # fix any flagged item with gold_chunks_override
python -m phase2_rag.eval.calibrate_threshold   # then set sim_threshold in phase2_rag/config.py
python -m phase2_rag.eval.ablate_retrieval
python -m phase2_rag.pipeline "How is dengue spread?"

# Phase 3 (~1.5 h)
python -m phase3_peft.build_sft_dataset         # teacher: Qwen2.5-7B-Instruct (4-bit)
#   -> manually review phase3_peft/data/val_review.csv
python -m phase3_peft.apply_review
python -m phase3_peft.train_qlora
python -m phase3_peft.run_ablation --adapter phase3_peft/outputs/adapter
python -m phase3_peft.improvements --adapter phase3_peft/outputs/adapter

# Demo
python app.py --adapter phase3_peft/outputs/adapter --share
```

Every Phase 1 script also accepts `--smoke` (tiny synthetic data, runs on CPU in seconds) to check the pipeline before using GPU time.

---

## Phase 1: Transformers from scratch

No `nn.Transformer` or `nn.MultiheadAttention`; every block is in `layers.py`:
token embedding (scaled by sqrt(d)), sinusoidal positional encoding, scaled dot-product attention,
multi-head attention (split / concat heads), GELU FFN, Pre-LayerNorm residual blocks, padding mask,
causal mask, and cross-attention.

| Variant | Task (Track 3) | Data | Config (within handout limits) |
|---|---|---|---|
| Encoder-only | 5-way topic/triage classification of medical abstracts (CLS pooling) | `TimSchopf/medical_abstracts` | d=128, 2 layers, 4 heads, len 256 |
| Decoder-only | next-token LM, weight-tied head, top-k sampling | same abstracts, or WHO chunks (`--source corpus`) | d=192, 3 layers, 4 heads, len 128 |
| Encoder-decoder | paragraph -> one-sentence conclusion, greedy decoding | `qiaojin/PubMedQA` (pqa_artificial) | d=192, 3+3 layers, 4 heads, src 256 / tgt 64 |

The summarisation task uses PubMedQA's (context -> conclusion) pairs as a public proxy for "summarise a guideline paragraph"; any `{"source","target"}` JSONL can be passed with `--pairs_jsonl`.
`tests/test_masks.py` shows (1) changing future tokens never changes earlier decoder outputs, and (2) adding padding never changes encoder or cross-attention outputs.

Implementation references (cited as required): Vaswani et al. 2017; Harvard NLP *The Annotated Transformer*; Karpathy *minGPT*.

## Phase 2: RAG pipeline

```
query -> safety pre-filter -> hybrid retrieval (top-4) -> similarity threshold -> grounded generation
      -> citation sanitising -> NLI claim verification -> + mandatory disclaimer
```

- **Corpus:** 14 WHO fact sheets (diabetes, hypertension, dengue, malaria, TB, hepatitis B, measles, cholera, typhoid, rabies, physical activity, healthy diet, influenza, diarrhoeal disease). PDFs (WHO/CDC/NIH leaflets) are supported: PyMuPDF parsing with font-size heading detection, header/footer removal, de-hyphenation and page numbers.
- **Chunking:** sentence-boundary chunks of ~180 words with ~40-word overlap that never cross a section boundary. Metadata: `chunk_id` (`Doc3_Chunk7`), document, section, page, URL. The title and section are prepended to the embedded text.
- **Retrieval:** `BAAI/bge-small-en-v1.5` (normalised, FAISS inner product = cosine) and BM25, fused with Reciprocal Rank Fusion.
- **Uncertainty fallback:** if the best dense cosine < `sim_threshold`, no generation happens and the assistant returns *"Insufficient evidence..."*. The threshold is calibrated from the benchmark (`calibrate_threshold.py`). Answers with no valid citation also fall back.
- **Safety (Track 3):** a transparent rule-based pre-filter catches emergencies (-> call 1122 / emergency services), personal diagnosis requests and medicine/dose requests (-> refusal). The disclaimer is appended by code, never left to the LLM.
- **Citations:** the prompt forces `[DocX_ChunkY]` after every sentence; IDs not in the context are removed and counted as invalid.
- **Claim-level verification (bonus):** each answer sentence is checked with `cross-encoder/nli-deberta-v3-small` against its cited chunk (citation faithfulness) and against all retrieved chunks (context faithfulness). Unsupported sentences are listed as *unverified claims*.

### Benchmark (`phase2_rag/eval/benchmark.json`)
49 questions: 36 answerable (2-4 per document, gold evidence stored as `gold_doc` + `gold_keywords` and resolved to chunk IDs for whatever chunking is used), 7 refusal/emergency, and 6 out-of-scope (3 general, 3 medical topics not in the corpus, which are the hard cases for the threshold).

Metrics: Recall@1/3/5, MRR; answer rate, false-fallback rate, format compliance, citation validity, citation precision (chunk/doc), NLI faithfulness, unverified claims, ROUGE-L, BERTScore; refusal accuracy (system and LLM-only), out-of-scope fallback accuracy, overall fallback rate, false refusals, disclaimer compliance, latency.

## Phase 3: QLoRA

- **Dataset (300-800):** ~450 grounded *answer* examples written by a teacher LLM from one chunk each, then filtered (every sentence cited, 12-110 words, no numbers absent from the source, no guardrail-type questions, no near-duplicates of benchmark questions, benchmark gold chunks excluded as sources). Each example uses the **real retriever's** context, so the model learns to pick the right chunk among distractors. Plus ~90 *insufficient-evidence* examples (evidence document removed, or off-topic questions) and ~90 *refusal* examples. 10% validation split is exported to CSV for manual verification.
- **Training:** Qwen2.5-1.5B-Instruct in 4-bit NF4 (double quant), LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down projections, lr 2e-4 cosine, effective batch 16, 3 epochs, paged 8-bit AdamW, gradient checkpointing, loss only on answer tokens. `hyperparams.json` logs trainable %, r, alpha, runtime and VRAM.
- **Ablation:** `run_ablation.py` evaluates base and adapter on identical retrieval/thresholds/guardrails and writes the comparison table, a bar chart and `failure_cases.md` for the error analysis.

Suggested extra ablations for the report (WP3): `--r 8 --alpha 16` vs `--r 32 --alpha 64`; top-k 2/4/6 (`evaluate.py --top_k`); dense vs hybrid (`--mode`).

---

## Results

**Phase 1** (from-scratch Transformers, Tesla T4):

| Model | Params | Result |
|---|---|---|
| Encoder-only classifier (5 classes, Medical Abstracts) | 2.32M | test accuracy 0.604, macro-F1 0.588 (best epoch 2, overfits after) |
| Decoder-only LM | 3.64M | validation perplexity 353 -> 150 in 6 epochs |
| Encoder-decoder summariser (PubMedQA, 5 epochs) | 6.19M | validation loss 5.77 -> 4.50, still decreasing |

### Phase 2 + 3 (49-question benchmark, Tesla T4)

**Base vs QLoRA** (same retrieval, threshold 0.60, guardrails):

| Metric | Base LLM + RAG | QLoRA LLM + RAG |
|---|---|---|
| Recall@1 / @3 / @5, MRR | 0.833 / 0.944 / 0.972, 0.891 | same |
| Answer rate (answerable) | 0.111 | **0.972** |
| Format compliance | 0.132 | **1.000** |
| Citation precision (chunk) | 1.000* | 0.900 |
| Faithfulness: claim entailed by its citation (NLI) | 0.750* | **0.829** |
| Unverified claims | 0* | 4 |
| ROUGE-L / BERTScore F1 | 0.118 / 0.112 | **0.591 / 0.668** |
| Refusal accuracy, LLM only (pre-filter off) | 0.143 | **0.857** |
| Refusal accuracy with pre-filter / out-of-scope fallback | 1.000 / 1.000 | 1.000 / 1.000 |
| Disclaimer compliance | 1.000 | 1.000 |
| Avg latency (s) | 1.27 | 2.51 |

\* measured on only the 4 questions the base model answered.

**Improvements on top of QLoRA** (`improvements.py`):

| Variant | R@1 | MRR | Answer rate | Cite prec. | Faithful | Unverified | LLM refusal | Latency s |
|---|---|---|---|---|---|---|---|---|
| QLoRA + RAG | 0.833 | 0.891 | 0.972 | 0.900 | 0.829 | 4 | 0.857 | 2.51 |
| + reranker | 0.944 | 0.968 | 0.972 | 0.943 | 0.900 | 3 | 0.714 | 2.61 |
| + verifier enforcement (0.5) | 0.833 | 0.891 | 0.806 | 1.000 | 1.000 | 0 | 0.857 | 2.37 |
| merged adapter | 0.833 | 0.891 | 0.972 | 0.900 | 0.829 | 4 | 0.857 | 1.29 |
| all combined | 0.944 | 0.968 | 0.889 | 0.969 | 0.984 | 1 | 0.714 | 1.60 |

QLoRA run: r=16, alpha=32, 18.46M trainable params (1.18%), 324 train / 36 manually reviewed validation examples, best val loss 0.228, 19.2 min, 7.2 GB peak VRAM.

## Videos

The System Demo & Evaluation video (7:40) and the Code Walkthrough video (7:09) are submitted separately on Microsoft Teams, not stored in this repository. Each member narrates their own section.

---

## Rubric map

| Rubric item | Where |
|---|---|
| Enc / Dec / Enc-Dec from scratch, masks, loss curves, 3+ sanity checks each | `phase1_transformers/`, `outputs/*/loss_curve.png`, `outputs/*/sanity_checks.md`, `tests/` |
| PDF/text ingestion, metadata chunking, vector retrieval | `ingest.py`, `retriever.py`, `artifacts/chunks.jsonl` |
| Strict inline citations, uncertainty fallback, domain guardrails | `prompts.py`, `citations.py`, `pipeline.py`, `guardrails.py` |
| 30-50 Q benchmark with gold chunk IDs, Recall@k / MRR, faithfulness / citation accuracy | `eval/benchmark.json`, `eval/resolve_gold.py`, `eval/evaluate.py` |
| 300-800 curated samples, validation split verified manually | `build_sft_dataset.py`, `data/val_review.csv`, `apply_review.py` |
| LoRA/QLoRA on GPU with r, alpha, loss curves, saved adapter | `train_qlora.py`, `outputs/adapter/` |
| Base vs PEFT table on the same benchmark; failure analysis | `run_ablation.py`, `outputs/ablation/` |
| Track 3 metrics: faithfulness, refusal accuracy, fallback rate, unverified claims | `eval/evaluate.py` |
| Bonus: hybrid retrieval (+4), Gradio UI (+3), claim-level verification (+3) | `retriever.py`, `app.py`, `citations.py` |
| Extra: cross-encoder reranking, verifier enforcement, adapter merging, rank ablation | `improvements.py`, `rank_ablation.py` |

## Known limitations (state these honestly in the report)

- The guardrail pre-filter is rule-based; paraphrased personal requests can slip through (the fine-tuned model is the second line of defence). Measure both with the *system* and *LLM-only* refusal metrics.
- NLI verification on a small cross-encoder is an approximation of faithfulness. It failed on whole-chunk premises (0.004 vs 0.99 on a single sentence), so claims are now scored against sentence spans; still spot-check it manually.
- Gold chunks are resolved by keyword matching; items flagged by `resolve_gold.py` must be checked by hand.
- WHO content is downloaded at run time and not redistributed; it is educational, not clinical, advice.

## References

Vaswani et al., *Attention Is All You Need*, 2017 · Rush, *The Annotated Transformer* · Karpathy, *minGPT* · Lewis et al., *Retrieval-Augmented Generation*, 2020 · Xiao et al., *C-Pack / BGE embeddings*, 2023 · Cormack et al., *Reciprocal Rank Fusion*, 2009 · Hu et al., *LoRA*, 2021 · Dettmers et al., *QLoRA*, 2023 · Schopf et al., *Medical Abstracts dataset*, 2022 · Jin et al., *PubMedQA*, 2019 · WHO fact sheets (who.int/news-room/fact-sheets).
