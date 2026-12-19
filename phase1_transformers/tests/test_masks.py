"""
Correctness tests for masking and tensor shapes (run: python -m pytest phase1_transformers/tests -q).
These double as viva demos: they PROVE the causal mask blocks look-ahead and the
padding mask makes outputs independent of how much padding is added.
"""
import torch

from phase1_transformers.layers import make_causal_mask, make_padding_mask, MultiHeadAttention
from phase1_transformers.models import DecoderLM, EncoderClassifier, Seq2SeqTransformer

V, PAD = 50, 0


def test_causal_mask_shape_and_values():
    m = make_causal_mask(4)
    assert m.shape == (1, 1, 4, 4)
    assert m[0, 0].tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]


def test_attention_shapes():
    mha = MultiHeadAttention(32, 4, dropout=0.0)
    x = torch.randn(2, 7, 32)
    out = mha(x, x, make_padding_mask(torch.ones(2, 7, dtype=torch.long), PAD))
    assert out.shape == (2, 7, 32) and mha.last_attn.shape == (2, 4, 7, 7)


def test_decoder_has_no_lookahead():
    torch.manual_seed(0)
    m = DecoderLM(V, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=16, dropout=0.0).eval()
    a = torch.randint(1, V, (1, 10))
    b = a.clone()
    b[0, 6:] = torch.randint(1, V, (4,))       # change only the FUTURE tokens
    la, lb = m(a), m(b)
    assert torch.allclose(la[0, :6], lb[0, :6], atol=1e-5)   # positions 0..5 unaffected
    assert not torch.allclose(la[0, 6:], lb[0, 6:])


def test_encoder_padding_invariance():
    torch.manual_seed(0)
    m = EncoderClassifier(V, 3, pad_id=PAD, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32, dropout=0.0).eval()
    x = torch.randint(1, V, (1, 8))
    x_padded = torch.cat([x, torch.zeros(1, 5, dtype=torch.long)], 1)
    assert torch.allclose(m(x), m(x_padded), atol=1e-5)


def test_seq2seq_cross_attention_ignores_source_padding():
    torch.manual_seed(0)
    m = Seq2SeqTransformer(V, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_len=32, dropout=0.0, pad_id=PAD).eval()
    src = torch.randint(1, V, (1, 9))
    src_padded = torch.cat([src, torch.zeros(1, 4, dtype=torch.long)], 1)
    tgt = torch.randint(1, V, (1, 5))
    out = m(src, tgt)
    assert out.shape == (1, 5, V)
    assert torch.allclose(out, m(src_padded, tgt), atol=1e-5)
