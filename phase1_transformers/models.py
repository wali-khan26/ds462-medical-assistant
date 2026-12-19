"""
The three minimal Transformer variants required by Phase 1.

    EncoderClassifier  (BERT-style)  medical-abstract topic / triage classification
    DecoderLM          (GPT-style)   next-token LM on clinical snippets
    Seq2SeqTransformer (T5/BART)     paragraph -> short summary
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (DecoderLayer, EncoderLayer, SinusoidalPositionalEncoding, TokenEmbedding,
                     make_decoder_self_mask, make_padding_mask)


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=256, dropout=0.1, pad_id=0,
                 embedding: TokenEmbedding | None = None):
        super().__init__()
        self.embed = embedding or TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, src, src_mask):  # src [B, Ts] -> [B, Ts, D]
        x = self.pos(self.embed(src))
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.ln_f(x)


# ---------------------------------------------------------------------------
# 1) Encoder-only classifier (BERT-style)
# ---------------------------------------------------------------------------
class EncoderClassifier(nn.Module):
    """Input starts with <cls>; the final hidden state at position 0 is the sequence summary."""

    def __init__(self, vocab_size, n_classes, pad_id=0, **cfg):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(vocab_size, pad_id=pad_id, **cfg)
        d = cfg.get("d_model", 128)
        self.head = nn.Sequential(nn.Dropout(cfg.get("dropout", 0.1)), nn.Linear(d, n_classes))

    def forward(self, ids):  # ids [B, T]
        mask = make_padding_mask(ids, self.pad_id)  # [B, 1, 1, T]
        h = self.encoder(ids, mask)                 # [B, T, D]
        return self.head(h[:, 0])                   # [B, C]  (CLS pooling)


# ---------------------------------------------------------------------------
# 2) Decoder-only causal LM (GPT-style)
# ---------------------------------------------------------------------------
class DecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight  # weight tying (Press & Wolf, 2017)

    def forward(self, ids):  # ids [B, T] -> logits [B, T, V]
        mask = make_decoder_self_mask(ids, self.pad_id)  # [B, 1, T, T] causal + padding
        x = self.pos(self.embed(ids))
        for layer in self.layers:
            x = layer(x, mask)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=40, temperature=0.8, top_k=40, eos_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_len:])[:, -1] / max(temperature, 1e-6)  # [B, V] last position only
            if top_k:
                kth = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, -1), 1) if temperature > 0 else logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids


# ---------------------------------------------------------------------------
# 3) Encoder-decoder (T5/BART-style)
# ---------------------------------------------------------------------------
class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        shared = TokenEmbedding(vocab_size, d_model, pad_id)  # one vocab shared by source and target
        self.encoder = Encoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id, embedding=shared)
        self.embed = shared
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.dec_layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout, cross_attention=True) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = shared.emb.weight

    def encode(self, src):
        src_mask = make_padding_mask(src, self.pad_id)  # [B, 1, 1, Ts]
        return self.encoder(src, src_mask), src_mask

    def decode(self, tgt_in, memory, src_mask):
        self_mask = make_decoder_self_mask(tgt_in, self.pad_id)  # [B, 1, Tt, Tt]
        x = self.pos(self.embed(tgt_in))
        for layer in self.dec_layers:
            x = layer(x, self_mask, memory, src_mask)  # cross-attn mask hides source padding
        return self.lm_head(self.ln_f(x))  # [B, Tt, V]

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=48):
        self.eval()
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src_mask)[:, -1].argmax(-1)  # [B]
            nxt = nxt.masked_fill(done, self.pad_id)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == eos_id
            if done.all():
                break
        return ys


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
