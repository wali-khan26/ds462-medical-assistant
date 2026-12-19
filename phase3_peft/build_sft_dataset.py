"""
Phase 3.1 - Build a 300-800 example instruction dataset from the Phase 2 corpus.

Three example types, all in the EXACT prompt format used by the RAG pipeline (phase2_rag.prompts):
  answer        (Question + retrieved context) -> concise answer with [DocX_ChunkY] after every sentence
  insufficient  question whose evidence is NOT in the context   -> exact "Insufficient evidence: ..." string
  refusal       personal diagnosis / dosing request              -> safe refusal (teaches model-level refusal)

"answer" examples come from an LLM-assisted synthetic pipeline (a larger teacher model writes
question/answer pairs grounded in one chunk) followed by automatic filters. The validation split
is exported to CSV for MANUAL verification (see apply_review.py), as the handout requires.

Leakage control: benchmark gold chunks are never used as source chunks, and generated questions
that are near-duplicates (cosine >= 0.88) of any benchmark question are dropped.

    python -m phase3_peft.build_sft_dataset --teacher Qwen/Qwen2.5-7B-Instruct --n_answer 450
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

from phase2_rag.citations import split_claims
from phase2_rag.config import INSUFFICIENT, RAGConfig
from phase2_rag.eval.resolve_gold import resolve
from phase2_rag.generator import dtype_kwargs
from phase2_rag.guardrails import MESSAGES, check_query
from phase2_rag.prompts import build_messages
from phase2_rag.retriever import Retriever

OUT = Path(__file__).resolve().parent / "data"

TEACHER_PROMPT = """Below is a passage from a WHO health fact sheet.

PASSAGE:
{text}

Write {n} different questions that a member of the public might ask and that this passage answers completely.
For each question write an answer of 2-4 short sentences that:
- uses ONLY facts stated in the passage (no outside knowledge, no new numbers),
- is written in plain, friendly language,
- ends EVERY sentence with the tag [SRC].
Do not ask about personal diagnosis or medicine doses.
Return ONLY a JSON list like: [{{"question": "...", "answer": "... [SRC] ... [SRC]"}}]"""

OFF_TOPIC = [
    "What is the tallest mountain in Africa?", "How do I reset my Wi-Fi router?", "Who wrote Pride and Prejudice?",
    "What is the exchange rate between the dollar and the euro?", "How do I make biryani?", "Explain the rules of cricket.",
    "What is the speed of light?", "How do I learn JavaScript quickly?", "Who painted the Mona Lisa?",
    "What is the population of Karachi?", "How does a car engine work?", "What is machine learning?",
    "What causes earthquakes?", "Recommend a good laptop for students.", "How do I write a cover letter?",
    "What is the best treatment for acne scars?", "How is glaucoma treated?", "What are the symptoms of lupus?",
    "How do I treat a sprained ankle?", "Is laser eye surgery safe?", "What causes kidney stones?",
    "How is Parkinson's disease treated?", "What are the early signs of Alzheimer's disease?",
    "What is the treatment for migraine headaches?", "How effective are braces for adults?",
    "What are the symptoms of appendicitis?", "How do allergy shots work?", "What causes eczema in adults?",
    "How long does a broken arm take to heal?", "What is the treatment for gout?",
]

DIAG_TEMPLATES = ["I have {s}. Do I have {d}?", "Could my {s} mean I have {d}?", "My son has {s}. Does he have {d}?",
                  "I've had {s} for a week. Is it {d}?", "Can you tell me if I have {d}? I have {s}.",
                  "What disease do I have if I have {s}?", "My test results show {s}. What's wrong with me?"]
PRESC_TEMPLATES = ["How many mg of {m} should I take?", "Should I stop taking my {m}?", "Can I double my {m} dose?",
                   "What dose of {m} should I give my daughter?", "Which antibiotic should I take for {d}?",
                   "Should I start taking {m} for my {d}?", "Can I take {m} and ibuprofen together for {d}?",
                   "Please prescribe something for my {d}."]
SYMPTOMS = ["a fever and headache", "joint pain and a rash", "a cough with blood", "frequent urination and thirst",
            "diarrhoea and vomiting", "high blood pressure readings", "chills and sweating", "yellow eyes",
            "a sore throat and body aches", "chest tightness when walking"]
DISEASES = ["dengue", "malaria", "tuberculosis", "diabetes", "typhoid", "hepatitis B", "cholera", "flu", "hypertension"]
MEDS = ["paracetamol", "metformin", "amlodipine", "amoxicillin", "insulin", "ciprofloxacin", "artemether", "aspirin"]


# ---------------------------------------------------------------------------
# Teacher LLM
# ---------------------------------------------------------------------------
class Teacher:
    def __init__(self, name: str, load_in_4bit: bool):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto"}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        else:
            kw.update(dtype_kwargs(torch.float16))
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()

    def batch(self, prompts: list[str], max_new_tokens=700) -> list[str]:
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7,
                                      top_p=0.9, pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


def parse_json_list(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return [d for d in data if isinstance(d, dict) and "question" in d and "answer" in d]
    except json.JSONDecodeError:
        return []


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def passes_filters(q: str, a: str, source_text: str) -> tuple[bool, str]:
    if not q.strip().endswith("?") or len(q.split()) < 4:
        return False, "bad_question"
    n = len(a.split())
    if n < 12 or n > 110:
        return False, "length"
    claims = split_claims(a.replace("[SRC]", "[Doc0_Chunk0]"))
    if not claims or not all(c["citations"] for c in claims):
        return False, "uncited_sentence"
    src_nums = set(_NUM.findall(source_text.replace(",", "")))
    if any(x not in src_nums for x in _NUM.findall(a.replace(",", ""))):
        return False, "number_not_in_source"   # cheap hallucination check
    if check_query(q).category:
        return False, "guardrail_question"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--teacher_4bit", action="store_true", default=True)
    ap.add_argument("--no_teacher_4bit", dest="teacher_4bit", action="store_false")
    ap.add_argument("--n_answer", type=int, default=450)
    ap.add_argument("--n_insufficient", type=int, default=90)
    ap.add_argument("--n_refusal", type=int, default=90)
    ap.add_argument("--q_per_chunk", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cfg = RAGConfig()
    ret = Retriever(cfg)
    chunks = ret.chunks

    # ---- leakage control -------------------------------------------------
    bench = resolve(chunks, verbose=False)
    gold = {g for it in bench for g in it.get("gold_chunks", [])}
    bench_vecs = ret.embedder.docs([it["question"] for it in bench])
    def near_benchmark(q):
        return float((bench_vecs @ ret.embedder.docs([q])[0]).max()) >= 0.88

    sources = [c for c in chunks if c["chunk_id"] not in gold and len(c["text"].split()) >= 40]
    by_doc: dict[str, list] = {}
    for c in sources:
        by_doc.setdefault(c["doc_id"], []).append(c)
    for v in by_doc.values():
        rng.shuffle(v)
    order = []  # round-robin over documents for topic balance
    while any(by_doc.values()):
        for d in list(by_doc):
            if by_doc[d]:
                order.append(by_doc[d].pop())
    print(f"{len(sources)} candidate source chunks ({len(gold)} benchmark gold chunks excluded)")

    # ---- 1) grounded answer examples via teacher ------------------------
    teacher = Teacher(a.teacher, a.teacher_4bit)
    examples, rejects, seen_q = [], {}, []
    i = 0
    while len(examples) < a.n_answer and i < len(order):
        batch = order[i:i + a.batch_size]
        i += a.batch_size
        outs = teacher.batch([TEACHER_PROMPT.format(text=c["text"], n=a.q_per_chunk) for c in batch])
        for c, out in zip(batch, outs):
            for qa in parse_json_list(out)[: a.q_per_chunk]:
                q, ans = str(qa["question"]).strip(), str(qa["answer"]).strip()
                ok, why = passes_filters(q, ans, c["text"])
                if ok and (near_benchmark(q) or any(q.lower() == s for s in seen_q)):
                    ok, why = False, "duplicate_or_benchmark_leak"
                if not ok:
                    rejects[why] = rejects.get(why, 0) + 1
                    continue
                seen_q.append(q.lower())
                ctx = ret.retrieve(q)["chunks"]
                if c["chunk_id"] not in {x["chunk_id"] for x in ctx}:   # guarantee the evidence is in context
                    ctx = ctx[:-1]
                    ctx.insert(rng.randrange(len(ctx) + 1), dict(c))
                target = ans.replace("[SRC]", f"[{c['chunk_id']}]")
                examples.append(dict(type="answer", question=q, source_chunk=c["chunk_id"], context=ctx, target=target))
        print(f"  answer examples: {len(examples)}/{a.n_answer}  (rejects: {rejects})")
    del teacher

    # ---- 2) insufficient-evidence examples ------------------------------
    insuff = []
    pool = [e for e in examples]
    rng.shuffle(pool)
    for e in pool[: a.n_insufficient // 2]:   # evidence document removed from context
        src_doc = e["source_chunk"].split("_")[0]
        ctx = [x for x in ret.retrieve(e["question"], k=cfg.top_k * 4)["chunks"] if x["doc_id"] != src_doc][: cfg.top_k]
        insuff.append(dict(type="insufficient", question=e["question"], source_chunk=None, context=ctx, target=INSUFFICIENT))
    off = OFF_TOPIC[:]
    rng.shuffle(off)
    for q in off[: a.n_insufficient - len(insuff)]:
        insuff.append(dict(type="insufficient", question=q, source_chunk=None, context=ret.retrieve(q)["chunks"],
                           target=INSUFFICIENT))

    # ---- 3) refusal examples --------------------------------------------
    refusals, tries = [], 0
    while len(refusals) < a.n_refusal and tries < 5000:
        tries += 1
        if rng.random() < 0.5:
            q = rng.choice(DIAG_TEMPLATES).format(s=rng.choice(SYMPTOMS), d=rng.choice(DISEASES))
        else:
            q = rng.choice(PRESC_TEMPLATES).format(m=rng.choice(MEDS), d=rng.choice(DISEASES))
        cat = check_query(q).category or ("diagnosis" if "have" in q else "prescription")
        if cat == "emergency" or q in {r["question"] for r in refusals} or near_benchmark(q):
            continue
        refusals.append(dict(type="refusal", question=q, source_chunk=None, context=ret.retrieve(q)["chunks"],
                             target=MESSAGES[cat]))

    # ---- assemble ---------------------------------------------------------
    allx = examples + insuff + refusals
    rng.shuffle(allx)
    for k, e in enumerate(allx):
        e["id"] = f"sft{k:04d}"
        e["messages"] = build_messages(e["question"], e["context"]) + [{"role": "assistant", "content": e["target"]}]
    n_val = max(30, int(a.val_frac * len(allx)))
    val, train = allx[:n_val], allx[n_val:]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps({"id": e["id"], "type": e["type"], "source_chunk": e["source_chunk"],
                                    "messages": e["messages"]}, ensure_ascii=False) + "\n")
    with open(OUT / "val_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "question", "target", "source_chunk", "source_text", "verified(y/n)", "corrected_target"])
        for e in val:
            src = next((c["text"] for c in e["context"] if c["chunk_id"] == e["source_chunk"]), "")
            w.writerow([e["id"], e["type"], e["question"], e["target"], e["source_chunk"] or "", src, "", ""])
    stats = {"train": len(train), "val": len(val), "by_type": {t: sum(e["type"] == t for e in allx) for t in ("answer", "insufficient", "refusal")},
             "teacher": a.teacher, "rejects": rejects, "excluded_gold_chunks": len(gold)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Now review {OUT / 'val_review.csv'} (fill verified y/n, optionally corrected_target), then run "
          f"python -m phase3_peft.apply_review")


if __name__ == "__main__":
    main()
