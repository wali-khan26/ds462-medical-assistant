"""
Phase 1.3 - Encoder-Decoder (T5/BART-style) summariser: study/guideline paragraph -> short conclusion.

    python -m phase1_transformers.train_seq2seq                                   # PubMedQA paragraphs
    python -m phase1_transformers.train_seq2seq --pairs_jsonl data/guideline_pairs.jsonl
    python -m phase1_transformers.train_seq2seq --smoke
"""
import argparse
import os
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import Seq2SeqDataset, collate_s2s, load_pairs
from .models import Seq2SeqTransformer, count_params
from .tokenizer import WordTokenizer
from .utils import get_device, rouge_l, save_history, save_json, set_seed, warmup_cosine


def s2s_loss(model, src, tgt_in, tgt_out, pad_id, smoothing=0.0):
    logits = model(src, tgt_in)  # [B, Tt, V]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                           ignore_index=pad_id, label_smoothing=smoothing)


def evaluate(model, loader, device, pad_id):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for src, tin, tout in loader:
            src, tin, tout = src.to(device), tin.to(device), tout.to(device)
            tot += s2s_loss(model, src, tin, tout, pad_id).item() * src.size(0)
            n += src.size(0)
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_jsonl", default=None)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--d_ff", type=int, default=768)
    ap.add_argument("--max_src", type=int, default=256)
    ap.add_argument("--max_tgt", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_pairs", type=int, default=20000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out_dir", default="phase1_transformers/outputs/seq2seq")
    args = ap.parse_args()
    if args.smoke:
        args.max_src, args.max_tgt = 48, 16
    set_seed(42)
    device = get_device()

    pairs = load_pairs(args.max_pairs, args.pairs_jsonl, smoke=args.smoke)
    n_val, n_test = max(1, int(0.05 * len(pairs))), max(1, int(0.05 * len(pairs)))
    test_pairs, val_pairs, train_pairs = pairs[:n_test], pairs[n_test:n_test + n_val], pairs[n_test + n_val:]
    tok = WordTokenizer.train([s for s, _ in train_pairs] + [t for _, t in train_pairs], max_vocab=16000,
                              min_freq=2 if not args.smoke else 1)
    os.makedirs(args.out_dir, exist_ok=True)
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))

    coll = partial(collate_s2s, pad_id=tok.pad_id)
    train_dl = DataLoader(Seq2SeqDataset(train_pairs, tok, args.max_src, args.max_tgt), args.batch_size, shuffle=True, collate_fn=coll)
    val_dl = DataLoader(Seq2SeqDataset(val_pairs, tok, args.max_src, args.max_tgt), args.batch_size, collate_fn=coll)

    cfg = dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff,
               max_len=max(args.max_src, args.max_tgt), dropout=args.dropout)
    model = Seq2SeqTransformer(len(tok), pad_id=tok.pad_id, **cfg).to(device)
    print(f"Seq2seq: {count_params(model):,} params | vocab {len(tok)} | {len(train_pairs)} train pairs | device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(train_dl)
    sched = warmup_cosine(opt, int(0.06 * total), total)

    history, best, t0 = [], float("inf"), time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for src, tin, tout in train_dl:
            src, tin, tout = src.to(device), tin.to(device), tout.to(device)
            loss = s2s_loss(model, src, tin, tout, tok.pad_id, smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * src.size(0)
            n += src.size(0)
        val = evaluate(model, val_dl, device, tok.pad_id)
        # note: train loss includes label smoothing (0.1), so it sits slightly above an unsmoothed val loss
        history.append(dict(epoch=ep, train_loss=round(run / n, 4), val_loss=round(val, 4)))
        print(history[-1])
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(args.out_dir, "model.pt"))

    save_history(history, args.out_dir, "Encoder-decoder summariser")
    model.load_state_dict(torch.load(os.path.join(args.out_dir, "model.pt"), map_location=device)["model"])

    # ---- test ROUGE-L + qualitative sanity checks -------------------------
    model.eval()
    scores, lines = [], ["# Encoder-decoder sanity checks (greedy decoding)\n"]
    for i, (s, t) in enumerate(test_pairs[:200]):
        src = torch.tensor([tok.encode(s, max_len=args.max_src, add_eos=True)], device=device)
        hyp = tok.decode(model.greedy_decode(src, tok.bos_id, tok.eos_id, args.max_tgt)[0].tolist())
        scores.append(rouge_l(tok.decode(tok.encode(t)), hyp))
        if i < 5:
            lines += [f"**Source:** {s[:300]}...", f"**Reference:** {t}", f"**Model:** {hyp}", ""]
    metrics = dict(best_val_loss=best, test_rougeL=sum(scores) / len(scores), params=count_params(model),
                   train_minutes=round((time.time() - t0) / 60, 2), **cfg)
    save_json(metrics, os.path.join(args.out_dir, "metrics.json"))
    with open(os.path.join(args.out_dir, "sanity_checks.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("TEST", metrics)


if __name__ == "__main__":
    main()
