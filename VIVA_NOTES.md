# Viva notes (25 marks): what each of us must be able to explain

Notation: B batch, T sequence length, D d_model, H heads, Dh = D/H, V vocab, F FFN width.

## 1. Phase 1 tensor shapes

**Multi-head attention** (`layers.py`)
| step | shape |
|---|---|
| input x | [B, T, D] |
| W_q x, W_k x, W_v x | [B, T, D] each |
| split heads (view + transpose) | [B, H, T, Dh] |
| scores = QK^T / sqrt(Dh) | [B, H, Tq, Tk] |
| mask (broadcast) | padding [B,1,1,Tk], causal [1,1,T,T], decoder self [B,1,T,T] |
| softmax(scores) @ V | [B, H, Tq, Dh] |
| concat heads (transpose + view) -> W_o | [B, Tq, D] |

**Encoder classifier:** ids [B,T] (first token `<cls>`) -> embed+PE [B,T,128] -> 2 encoder layers -> LN -> take position 0 [B,128] -> Linear -> logits [B,5].

**Decoder LM:** ids [B,128] -> [B,128,192] -> 3 causal blocks -> LN -> tied head -> [B,128,V]. Target = input shifted left by one; loss = cross-entropy over B*T positions.

**Seq2seq:** src [B,Ts] -> encoder memory [B,Ts,192]; tgt_in = `<bos>` + target[:-1] [B,Tt]; decoder self-attn (causal+pad) then cross-attn (Q from decoder [B,Tt,D], K/V from memory [B,Ts,D], scores [B,H,Tt,Ts], masked by source padding) -> logits [B,Tt,V] vs tgt_out = target[1:] (teacher forcing).

## 2. Masking: why and what if

- **Causal mask** = lower-triangular; position i sees 0..i. *Remove it* -> training loss drops almost to 0 (the model copies the next token, which it can see) but generation is garbage, because at inference the future does not exist. `test_decoder_has_no_lookahead` proves ours works.
- **Padding mask** hides `<pad>` KEYS. *Remove it* -> the same sentence gets different outputs depending on how much padding its batch needed; `test_encoder_padding_invariance` shows ours is invariant.
- In the decoder we AND the two masks. In cross-attention only the source padding mask is used (the decoder may look at the whole source).
- We fill blocked scores with `finfo.min`, not `-inf`, so a fully masked row cannot produce NaN.
- **Why divide by sqrt(Dh)?** For random q, k with unit variance, q·k has variance Dh; large logits saturate softmax and kill gradients. Scaling restores unit variance.
- **Pre-LN** (`x + f(LN(x))`) keeps a clean residual path, so small models train without long warm-up; a final LayerNorm is needed after the stack.
- **Weight tying** shares the embedding matrix with the output projection (fewer parameters, better small-data LM). This is why the embedding is initialised with std 1/sqrt(D): otherwise initial logits are huge and the first loss is >100 instead of ~ln V.

## 3. RAG design choices and failure modes

- **Chunk size** (`ablate_retrieval.py`): small chunks -> precise citations but facts split across chunks; large chunks -> higher recall but more distractor text in the prompt and less precise citations. Chunks never cross section boundaries so a chunk's section label is always true.
- **Title + section prepended to the embedded text**: a chunk like "It is often preventable" carries no disease name by itself.
- **Hybrid RRF**: score = sum 1/(60 + rank). BM25 rescues exact terms (drug names, "ORS", numbers); dense rescues paraphrases ("high blood pressure" vs "hypertension"). RRF uses ranks, so no score normalisation is needed.
- **Threshold on dense cosine, not RRF**: RRF scores are rank-based and always look similar; cosine measures actual relevance. Raising it -> fewer hallucinations on out-of-scope questions but more false "insufficient evidence"; the calibration plot shows the trade-off (WP2).
- **Failure modes to discuss**: retrieval miss (vocabulary mismatch); right document, wrong chunk cited; hallucinated chunk ID (sanitised and counted); medical out-of-scope questions that score above the threshold (e.g. psoriasis vs a skin-related chunk) so the LLM must abstain; guardrail false negatives on paraphrased personal questions and false positives on general "dose" questions; PDF parsing noise; NLI judge errors on long premises.

## 4. LoRA / QLoRA

- **LoRA:** h = W x + (alpha/r) B A x, A in R^{r x d_in} (random init), B in R^{d_out x r} (zeros) -> at step 0 the model is exactly the base model. Only A, B train.
- **Parameters per matrix:** r (d_in + d_out). For Qwen2.5-1.5B (hidden 1536, MLP 8960, 28 layers, k/v out 256) with r=16 on all 7 projections: about 18.5M trainable params, roughly 1.2% of 1.54B (check `hyperparams.json`).
- **What if r doubles?** Trainable params double, capacity rises, overfitting risk on ~600 examples rises. **What if alpha doubles (r fixed)?** The update is scaled 2x, similar to a larger learning rate for the adapter. Keeping alpha/r = 2 when changing r keeps the effective step size comparable.
- **QLoRA:** base weights stored in 4-bit NF4 (quantiles of a normal distribution, matching weight statistics), double quantisation of the scale constants, computation in fp16, paged 8-bit optimiser to survive memory spikes. Gradients flow through the frozen dequantised weights into A and B only.
- **Prompt masking:** labels = -100 on system+context+question tokens, so the loss only teaches the answer (citation style, abstention, refusal). Without it most of the loss is spent re-predicting the retrieved context.
- **Why fine-tune at all if RAG works?** Small base models drift from the format (missing or invented citation IDs, long answers, answering when the context lacks the answer). The ablation measures exactly these: format compliance, citation validity/precision, abstention and model-level refusal.
- **Same prompt at train and test** (`build_messages`): if formats differ, the adapter's gains do not transfer.
