"""
Transformer building blocks implemented from scratch in PyTorch.
No nn.Transformer / nn.MultiheadAttention is used anywhere.

Notation used in the shape comments:
    B = batch size, T = sequence length (Tq queries, Tk keys), D = d_model,
    H = number of heads, Dh = D // H (per-head dim), F = FFN hidden size, V = vocab size

Mask convention (used everywhere in this repo):
    a boolean tensor broadcastable to [B, H, Tq, Tk]; True = "may attend", False = "blocked".

References (cited as the handout requires):
    - Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
    - Harvard NLP, "The Annotated Transformer" (nlp.seas.harvard.edu/annotated-transformer).
    - A. Karpathy, minGPT (github.com/karpathy/minGPT).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """ids [B, Tk] -> [B, 1, 1, Tk]; False where the KEY position is padding."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T: int, device=None) -> torch.Tensor:
    """[1, 1, T, T] lower-triangular: query i may attend to keys 0..i only (no look-ahead)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None, :, :]


def make_decoder_self_mask(tgt_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Causal AND padding: [B, 1, T, T]."""
    T = tgt_ids.size(1)
    return make_padding_mask(tgt_ids, pad_id) & make_causal_mask(T, tgt_ids.device)


# ---------------------------------------------------------------------------
# Embeddings + positional encoding
# ---------------------------------------------------------------------------
class TokenEmbedding(nn.Module):
    """Lookup table; scaled by sqrt(D) as in Vaswani et al. so it is not swamped by the PE."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # std = 1/sqrt(D): after the sqrt(D) scaling the embeddings have unit variance, and when the
        # LM head is weight-tied to this table the initial logits stay ~N(0,1) (loss ~ ln V, not 100+)
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:  # [B, T] -> [B, T, D]
        return self.emb(ids) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/D)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/D))."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                                   # [L, 1]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # [D/2]
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)              # [1, L, D]
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [B, T, D]
        return self.dropout(x + self.pe[:, : x.size(1)])


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Module | None = None):
    """
    q [B, H, Tq, Dh], k [B, H, Tk, Dh], v [B, H, Tk, Dh], mask broadcastable to [B, H, Tq, Tk]
    returns out [B, H, Tq, Dh], weights [B, H, Tq, Tk]
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # [B, H, Tq, Tk]
    if mask is not None:
        # use the dtype's most negative finite value instead of -inf so a fully-masked row
        # (e.g. a padding query) gives a uniform softmax instead of NaN
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.last_attn = None  # kept for visualisation / sanity checks

    def _split(self, x):  # [B, T, D] -> [B, H, T, Dh]
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        """Self-attention: x_q is x_kv.  Cross-attention: x_q = decoder states, x_kv = encoder memory."""
        q, k, v = self._split(self.w_q(x_q)), self._split(self.w_k(x_kv)), self._split(self.w_v(x_kv))
        out, w = scaled_dot_product_attention(q, k, v, mask, self.attn_drop)  # [B, H, Tq, Dh]
        self.last_attn = w.detach()
        B, _, Tq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.h * self.d_k)  # concat heads [B, Tq, D]
        return self.w_o(out)


class FeedForward(nn.Module):
    """Position-wise FFN: D -> F -> D with GELU."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Layers (Pre-LayerNorm residual blocks: x = x + Sublayer(LN(x)))
# Pre-LN trains more stably than the original Post-LN for small models and few
# warm-up steps (Xiong et al., 2020); a final LayerNorm is applied after the stack.
# ---------------------------------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):  # x [B, T, D], src_mask [B, 1, 1, T]
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, src_mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    """GPT block when cross_attention=False; T5/BART decoder block when True."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, cross_attention=False):
        super().__init__()
        self.ln1, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attention = cross_attention
        if cross_attention:
            self.ln2 = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, memory=None, memory_mask=None):
        # x [B, Tt, D]; self_mask [B, 1, Tt, Tt] (causal+pad); memory [B, Ts, D]; memory_mask [B, 1, 1, Ts]
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, self_mask))
        if self.cross_attention:
            x = x + self.drop(self.cross_attn(self.ln2(x), memory, memory_mask))  # queries from decoder, K/V from encoder
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x
