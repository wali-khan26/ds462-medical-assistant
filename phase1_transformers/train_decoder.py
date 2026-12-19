"""
Phase 1.2 - Decoder-only (GPT-style) causal language model on clinical text.

    python -m phase1_transformers.train_decoder                    # medical abstracts
    python -m phase1_transformers.train_decoder --source corpus    # Phase 2 WHO guideline chunks
    python -m phase1_transformers.train_decoder --smoke
"""
import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import LMDataset, load_lm_texts
from .models import DecoderLM, count_params
from .tokenizer import WordTokenizer
from .utils import get_device, save_history, save_json, set_seed, warmup_cosine


def lm_loss(model, x, y, pad_id):
    logits = model(x)                                            # [B, T, V]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=pad_id)


def evaluate(model, loader, device, pad_id):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            tot += lm_loss(model, x, y, pad_id).item() * x.size(0)
            n += x.size(0)
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["abstracts", "corpus"], default="abstracts")
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--d_ff", type=int, default=768)
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--max_docs", type=int, default=8000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out_dir", default="phase1_transformers/outputs/decoder")
    args = ap.parse_args()
    if args.smoke:
        args.block_size = 32
    set_seed(42)
    device = get_device()

    texts = load_lm_texts(args.source, max_docs=args.max_docs, smoke=args.smoke)
    tok = WordTokenizer.train(texts, max_vocab=12000, min_freq=2 if not args.smoke else 1)
    os.makedirs(args.out_dir, exist_ok=True)
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))

    # split by document (not by window) so validation text is unseen
    n_val_docs = max(1, int(0.1 * len(texts)))
    train_ds, val_ds = LMDataset(texts[n_val_docs:], tok, args.block_size), LMDataset(texts[:n_val_docs], tok, args.block_size)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, args.batch_size)

    cfg = dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff,
               max_len=args.block_size, dropout=args.dropout)
    model = DecoderLM(len(tok), pad_id=tok.pad_id, **cfg).to(device)
    print(f"Decoder LM: {count_params(model):,} params | vocab {len(tok)} | {len(train_ds)} train windows | device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    total = args.epochs * len(train_dl)
    sched = warmup_cosine(opt, int(0.05 * total), total)

    history, best, t0 = [], float("inf"), time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = lm_loss(model, x, y, tok.pad_id)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * x.size(0)
            n += x.size(0)
        val = evaluate(model, val_dl, device, tok.pad_id)
        history.append(dict(epoch=ep, train_loss=round(run / n, 4), val_loss=round(val, 4), val_ppl=round(math.exp(val), 2)))
        print(history[-1])
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(args.out_dir, "model.pt"))

    save_history(history, args.out_dir, "Decoder-only causal LM")
    model.load_state_dict(torch.load(os.path.join(args.out_dir, "model.pt"), map_location=device)["model"])
    save_json(dict(best_val_loss=best, best_val_ppl=math.exp(best), params=count_params(model),
                   train_minutes=round((time.time() - t0) / 60, 2), source=args.source, **cfg),
              os.path.join(args.out_dir, "metrics.json"))

    # ---- qualitative sanity checks -------------------------------------
    prompts = ["patients with hypertension", "the risk of", "treatment with", "in children under"]
    lines = ["# Decoder-only sanity checks (top-k sampling, T=0.8)\n"]
    torch.manual_seed(0)
    for p in prompts:
        ids = torch.tensor([tok.encode(p, add_bos=True)], device=device)
        out = model.generate(ids, max_new_tokens=30, temperature=0.8, top_k=40, eos_id=tok.eos_id)
        lines.append(f"- **{p}** -> {tok.decode(out[0].tolist())}")
    with open(os.path.join(args.out_dir, "sanity_checks.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
