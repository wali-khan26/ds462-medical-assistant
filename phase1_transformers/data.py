"""
Datasets for the three Phase 1 toy tasks (Track 3: Patient-Safe Medical Q&A).

Encoder  : TimSchopf/medical_abstracts  - 5 classes of medical abstracts
           (neoplasms, digestive, nervous system, cardiovascular, general pathological)
Decoder  : the same abstracts (or the Phase 2 guideline chunks) as clinical text for next-token LM
Enc-Dec  : qiaojin/PubMedQA (pqa_artificial) - study paragraphs -> one-sentence conclusion
           (a public proxy for "summarise a guideline paragraph"; any JSONL of
           {"source": ..., "target": ...} pairs can be used instead with --pairs_jsonl)

Every loader also has a tiny synthetic `smoke` mode so the code can be tested offline.
"""
from __future__ import annotations

import json
import random
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

MEDICAL_ABSTRACT_LABELS = ["Neoplasms", "Digestive system diseases", "Nervous system diseases",
                           "Cardiovascular diseases", "General pathological conditions"]


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------
def _pick_columns(ds):
    """Find the text column (longest strings) and label column (ints) without hard-coding names."""
    sample = ds[0]
    text_col = max((k for k, v in sample.items() if isinstance(v, str)), key=lambda k: len(sample[k]))
    label_col = next(k for k, v in sample.items() if isinstance(v, int))
    return text_col, label_col


def load_classification(max_train=12000, max_test=2000, smoke=False, seed=42):
    if smoke:
        return _smoke_classification()
    from datasets import load_dataset
    ds = load_dataset("TimSchopf/medical_abstracts")
    text_col, label_col = _pick_columns(ds["train"])
    labels = sorted(set(ds["train"][label_col]))
    remap = {l: i for i, l in enumerate(labels)}  # dataset labels are 1..5 -> 0..4
    def take(split, n):
        d = ds[split].shuffle(seed=seed).select(range(min(n, len(ds[split]))))
        return [(t, remap[l]) for t, l in zip(d[text_col], d[label_col])]
    names = MEDICAL_ABSTRACT_LABELS if len(labels) == 5 else [str(l) for l in labels]
    return take("train", max_train), take("test", max_test), names


def load_lm_texts(source="abstracts", max_docs=8000, corpus_chunks="../phase2_rag/artifacts/chunks.jsonl",
                  smoke=False, seed=42) -> List[str]:
    if smoke:
        return [t for t, _ in _smoke_classification()[0]] * 3
    if source == "corpus":
        with open(corpus_chunks, encoding="utf-8") as f:
            return [json.loads(l)["text"] for l in f]
    from datasets import load_dataset
    d = load_dataset("TimSchopf/medical_abstracts")["train"].shuffle(seed=seed)
    text_col, _ = _pick_columns(d)
    return d.select(range(min(max_docs, len(d))))[text_col]


def load_pairs(max_pairs=20000, pairs_jsonl=None, smoke=False, seed=42) -> List[Tuple[str, str]]:
    if smoke:
        return _smoke_pairs()
    if pairs_jsonl:
        with open(pairs_jsonl, encoding="utf-8") as f:
            return [(r["source"], r["target"]) for r in map(json.loads, f)]
    from datasets import load_dataset
    d = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train").shuffle(seed=seed)
    d = d.select(range(min(max_pairs, len(d))))
    return [(" ".join(c["contexts"]), a) for c, a in zip(d["context"], d["long_answer"])]


# ---------------------------------------------------------------------------
# Torch datasets
# ---------------------------------------------------------------------------
class ClassificationDataset(Dataset):
    def __init__(self, rows, tok, max_len):
        self.items = [(tok.encode(t, add_cls=True, max_len=max_len), y) for t, y in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class LMDataset(Dataset):
    """Concatenate all documents (separated by <eos>) and cut into fixed windows of block_size+1."""

    def __init__(self, texts, tok, block_size):
        stream = []
        for t in texts:
            stream += tok.encode(t, add_bos=True, add_eos=True)
        n = (len(stream) - 1) // block_size
        self.data = torch.tensor(stream[: n * block_size + 1], dtype=torch.long)
        self.block = block_size
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        chunk = self.data[i * self.block: (i + 1) * self.block + 1]
        return chunk[:-1], chunk[1:]  # input, next-token target (shifted by one)


class Seq2SeqDataset(Dataset):
    def __init__(self, pairs, tok, max_src, max_tgt):
        self.items = [(tok.encode(s, max_len=max_src, add_eos=True), tok.encode(t, add_bos=True, add_eos=True, max_len=max_tgt))
                      for s, t in pairs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def pad_batch(seqs, pad_id):
    T = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (T - len(s)) for s in seqs], dtype=torch.long)


def collate_cls(batch, pad_id):
    ids, ys = zip(*batch)
    return pad_batch(list(ids), pad_id), torch.tensor(ys)


def collate_s2s(batch, pad_id):
    src, tgt = zip(*batch)
    src, tgt = pad_batch(list(src), pad_id), pad_batch(list(tgt), pad_id)
    return src, tgt[:, :-1], tgt[:, 1:]  # teacher forcing: decoder input / gold next tokens


# ---------------------------------------------------------------------------
# Synthetic smoke-test data (offline; for checking the pipeline only)
# ---------------------------------------------------------------------------
_SMOKE = {
    0: ["tumour biopsy showed malignant cells and chemotherapy was started",
        "metastatic carcinoma of the lung treated with radiotherapy"],
    1: ["patients with gastric ulcer and liver cirrhosis had abdominal pain",
        "colon inflammation and diarrhoea were assessed by endoscopy"],
    2: ["seizure frequency in epilepsy and headache in migraine were recorded",
        "stroke patients showed reduced nerve conduction and memory loss"],
    3: ["hypertension and coronary artery disease increased heart failure risk",
        "blood pressure and cholesterol were linked to myocardial infarction"],
    4: ["fever inflammation and infection markers were measured in serum",
        "general pathological changes with oedema and necrosis were observed"],
}


def _smoke_classification():
    rng = random.Random(0)
    rows = []
    for y, sents in _SMOKE.items():
        for _ in range(60):
            words = rng.choice(sents).split()
            rng.shuffle(words)
            rows.append((" ".join(words[: rng.randint(5, len(words))]), y))
    rng.shuffle(rows)
    return rows[:240], rows[240:], MEDICAL_ABSTRACT_LABELS


def _smoke_pairs():
    pairs = []
    for sents in _SMOKE.values():
        for s in sents:
            pairs.append((s + " . the study included adults and children .", " ".join(s.split()[:4])))
    return pairs * 20
