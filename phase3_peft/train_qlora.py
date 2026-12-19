"""
Phase 3.2 - QLoRA fine-tuning of the Phase 2 LLM (Colab T4 / Kaggle T4/P100).

    python -m phase3_peft.train_qlora                         # 4-bit QLoRA (default)
    python -m phase3_peft.train_qlora --no_4bit               # 16-bit LoRA (needs more VRAM)
    python -m phase3_peft.train_qlora --r 8 --alpha 16 --out_dir phase3_peft/outputs/adapter_r8

Dataset formatting (key viva point): each example is a chat [system, user(context+question), assistant(target)].
We render it with the model's own chat template, and mask the prompt tokens with label -100 so the loss is
computed ONLY on the assistant answer (plus its end-of-turn token). The prompt is built by the same
phase2_rag.prompts.build_messages() used at inference, so train and test prompts are identical.

LoRA: W' = W + (alpha / r) * B @ A,   A in R^{r x d_in}, B in R^{d_out x r}, B initialised to 0
      -> only A and B are trained; the 4-bit NF4 base weights W stay frozen.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch

DATA = Path(__file__).resolve().parent / "data"


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def _ids(x):
    """apply_chat_template returns a list in transformers 4.x and a BatchEncoding in newer versions."""
    return list(x["input_ids"] if hasattr(x, "keys") else x)


def tokenize_example(ex, tok, max_len):
    msgs = ex["messages"]
    prompt_ids = _ids(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
    full_ids = _ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
    if full_ids[: len(prompt_ids)] != prompt_ids:  # template not prefix-stable -> build manually
        ans = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        full_ids = prompt_ids + ans
    # Qwen's template appends "\n" after <|im_end|>; drop trailing newline tokens so the last label is <|im_end|>
    while len(full_ids) > len(prompt_ids) + 1 and tok.decode(full_ids[-1:]).strip() == "":
        full_ids = full_ids[:-1]
    if len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        T = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), T), -100, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def plot_losses(log_history, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(int(h["step"]), float(h["loss"])) for h in log_history if "loss" in h]
    ev = [(int(h["step"]), float(h["eval_loss"])) for h in log_history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(5.4, 3.3), dpi=150)
    if tr:
        ax.plot(*zip(*tr), label="train loss", alpha=0.85)
    if ev:
        ax.plot(*zip(*ev), marker="o", label="validation loss")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy (answer tokens)")
    ax.set_title("QLoRA fine-tuning")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curve.png"))
    with open(os.path.join(out_dir, "log_history.csv"), "w", newline="") as f:
        keys = sorted({k for h in log_history for k in h})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log_history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--no_4bit", dest="use_4bit", action="store_false")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", nargs="+",
                    default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="phase3_peft/outputs/adapter")
    a = ap.parse_args()

    from phase2_rag.generator import dtype_kwargs
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments, set_seed)
    set_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_raw = load_jsonl(DATA / "train.jsonl")
    val_path = DATA / "val_verified.jsonl" if (DATA / "val_verified.jsonl").exists() else DATA / "val.jsonl"
    val_raw = load_jsonl(val_path)
    train_ds = [t for t in (tokenize_example(e, tok, a.max_len) for e in train_raw) if t]
    val_ds = [t for t in (tokenize_example(e, tok, a.max_len) for e in val_raw) if t]
    print(f"train {len(train_ds)}/{len(train_raw)} | val {len(val_ds)}/{len(val_raw)} ({val_path.name}) "
          f"| dropped >{a.max_len} tokens: {len(train_raw) - len(train_ds) + len(val_raw) - len(val_ds)}")
    lens = sorted(len(t["input_ids"]) for t in train_ds)
    print(f"sequence length median {lens[len(lens)//2]}, max {lens[-1]}; answer tokens median "
          f"{sorted(sum(l != -100 for l in t['labels']) for t in train_ds)[len(train_ds)//2]}")

    # ---- model -------------------------------------------------------------
    if a.use_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.base_model, device_map="auto", **dtype_kwargs(torch.float16))
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=a.target_modules,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    for n, p in model.named_parameters():   # keep trainable LoRA weights in fp32 (AMP-safe on T4)
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # bitsandbytes packs two 4-bit weights per stored byte, so count Params4bit elements twice
    total = sum(p.numel() * (2 if p.__class__.__name__ == "Params4bit" else 1) for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} = {100 * trainable / total:.3f}%")

    steps_per_epoch = math.ceil(len(train_ds) / (a.batch_size * a.grad_accum))
    warmup_steps = max(1, int(0.05 * a.epochs * steps_per_epoch))  # 5% warm-up (warmup_ratio was removed in transformers 5)
    args = TrainingArguments(
        output_dir=os.path.join(a.out_dir, "checkpoints"), num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=warmup_steps, weight_decay=0.0, logging_steps=5, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        fp16=torch.cuda.is_available(), optim="paged_adamw_8bit" if a.use_4bit else "adamw_torch",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", seed=a.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    result = trainer.train()
    runtime = time.time() - t0

    model.save_pretrained(a.out_dir)  # adapter only (a few MB)
    tok.save_pretrained(a.out_dir)
    plot_losses(trainer.state.log_history, a.out_dir)
    hp = dict(base_model=a.base_model, method="QLoRA (4-bit NF4, double quant)" if a.use_4bit else "LoRA (fp16)",
              r=a.r, alpha=a.alpha, scaling=a.alpha / a.r, dropout=a.dropout, target_modules=a.target_modules,
              trainable_params=trainable, total_params=total, trainable_pct=100 * trainable / total,
              epochs=a.epochs, lr=a.lr, effective_batch=a.batch_size * a.grad_accum, max_len=a.max_len,
              n_train=len(train_ds), n_val=len(val_ds), val_file=val_path.name,
              final_train_loss=result.training_loss,
              best_eval_loss=trainer.state.best_metric, runtime_min=round(runtime / 60, 1),
              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0)
    Path(a.out_dir, "hyperparams.json").write_text(json.dumps(hp, indent=2))
    print(json.dumps(hp, indent=2))


if __name__ == "__main__":
    main()
