"""
Phase 1.1 - Encoder-only (BERT-style) medical abstract topic/triage classifier.

    python -m phase1_transformers.train_encoder            # real data (Colab/Kaggle)
    python -m phase1_transformers.train_encoder --smoke    # offline synthetic check
"""
import argparse
import os
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from .data import ClassificationDataset, collate_cls, load_classification
from .models import EncoderClassifier, count_params
from .tokenizer import WordTokenizer
from .utils import get_device, macro_f1, save_history, save_json, set_seed, warmup_cosine


def evaluate(model, loader, device):
    model.eval()
    tot, n, y_true, y_pred = 0.0, 0, [], []
    with torch.no_grad():
        for ids, y in loader:
            ids, y = ids.to(device), y.to(device)
            logits = model(ids)
            tot += F.cross_entropy(logits, y, reduction="sum").item()
            n += y.numel()
            y_true += y.tolist()
            y_pred += logits.argmax(-1).tolist()
    return tot / n, y_true, y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--d_ff", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_train", type=int, default=12000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out_dir", default="phase1_transformers/outputs/encoder")
    args = ap.parse_args()
    if args.smoke:
        args.max_len = 64
    set_seed(42)
    device = get_device()

    train_rows, test_rows, label_names = load_classification(max_train=args.max_train, smoke=args.smoke)
    tok = WordTokenizer.train([t for t, _ in train_rows], max_vocab=15000, min_freq=2 if not args.smoke else 1)
    os.makedirs(args.out_dir, exist_ok=True)
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))

    full = ClassificationDataset(train_rows, tok, args.max_len)
    n_val = max(1, int(0.1 * len(full)))
    train_ds, val_ds = random_split(full, [len(full) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    test_ds = ClassificationDataset(test_rows, tok, args.max_len)
    coll = partial(collate_cls, pad_id=tok.pad_id)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, collate_fn=coll)
    val_dl = DataLoader(val_ds, args.batch_size, collate_fn=coll)
    test_dl = DataLoader(test_ds, args.batch_size, collate_fn=coll)

    cfg = dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff,
               max_len=args.max_len, dropout=args.dropout)
    model = EncoderClassifier(len(tok), len(label_names), pad_id=tok.pad_id, **cfg).to(device)
    print(f"Encoder classifier: {count_params(model):,} params | vocab {len(tok)} | device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(train_dl)
    sched = warmup_cosine(opt, int(0.06 * total), total)

    history, best, t0 = [], float("inf"), time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for ids, y in train_dl:
            ids, y = ids.to(device), y.to(device)
            loss = F.cross_entropy(model(ids), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * y.numel()
            n += y.numel()
        val_loss, yt, yp = evaluate(model, val_dl, device)
        acc = sum(a == b for a, b in zip(yt, yp)) / len(yt)
        history.append(dict(epoch=ep, train_loss=round(run / n, 4), val_loss=round(val_loss, 4), val_acc=round(acc, 4)))
        print(history[-1])
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "cfg": cfg, "labels": label_names}, os.path.join(args.out_dir, "model.pt"))

    save_history(history, args.out_dir, "Encoder-only classifier")
    ckpt = torch.load(os.path.join(args.out_dir, "model.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    test_loss, yt, yp = evaluate(model, test_dl, device)
    metrics = dict(test_loss=test_loss, test_acc=sum(a == b for a, b in zip(yt, yp)) / len(yt),
                   test_macro_f1=macro_f1(yt, yp, len(label_names)), params=count_params(model),
                   train_minutes=round((time.time() - t0) / 60, 2), **cfg)
    save_json(metrics, os.path.join(args.out_dir, "metrics.json"))
    print("TEST", metrics)

    # ---- qualitative sanity checks -------------------------------------
    probes = [
        "A randomized trial of chemotherapy and radiotherapy in patients with metastatic breast carcinoma.",
        "Elevated blood pressure and cholesterol were associated with coronary artery disease and myocardial infarction.",
        "Patients with refractory epilepsy showed reduced seizure frequency after vagus nerve stimulation.",
        "Endoscopic findings in patients with gastric ulcer and Helicobacter pylori infection.",
    ] + [t for t, _ in test_rows[:2]]
    model.eval()
    lines = ["# Encoder-only sanity checks\n", "| input (truncated) | predicted | confidence |", "|---|---|---|"]
    with torch.no_grad():
        for p in probes:
            ids = torch.tensor([tok.encode(p, add_cls=True, max_len=args.max_len)], device=device)
            prob = torch.softmax(model(ids), -1)[0]
            k = int(prob.argmax())
            lines.append(f"| {p[:90]} | {label_names[k]} | {prob[k]:.2f} |")
    with open(os.path.join(args.out_dir, "sanity_checks.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
