"""
Word-level tokenizer written from scratch (no HuggingFace tokenizers).

Why word-level?  The handout asks us to implement tokenization ourselves and keep
models tiny. A regex word/punctuation tokenizer with a frequency-capped vocabulary
is easy to explain in the viva and good enough for toy tasks.

Special tokens (fixed ids):
    0 <pad>  1 <unk>  2 <bos>  3 <eos>  4 <cls>  5 <sep>
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Iterable, List

PAD, UNK, BOS, EOS, CLS, SEP = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>", "<sep>"
SPECIALS = [PAD, UNK, BOS, EOS, CLS, SEP]

# words (incl. hyphenated / apostrophes), numbers (incl. decimals, %), single punctuation
_TOKEN_RE = re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:[.,]\d+)?%?|[^\sa-z\d]")


def basic_tokenize(text: str) -> List[str]:
    text = text.lower().replace("–", "-").replace("—", "-").replace("’", "'")
    return _TOKEN_RE.findall(text)


class WordTokenizer:
    def __init__(self, itos: List[str] | None = None):
        self.itos: List[str] = list(itos) if itos else list(SPECIALS)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    # ---- special ids -------------------------------------------------------
    pad_id = property(lambda self: self.stoi[PAD])
    unk_id = property(lambda self: self.stoi[UNK])
    bos_id = property(lambda self: self.stoi[BOS])
    eos_id = property(lambda self: self.stoi[EOS])
    cls_id = property(lambda self: self.stoi[CLS])
    sep_id = property(lambda self: self.stoi[SEP])

    def __len__(self) -> int:
        return len(self.itos)

    # ---- vocabulary --------------------------------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], max_vocab: int = 12000, min_freq: int = 2) -> "WordTokenizer":
        counts = Counter()
        for t in texts:
            counts.update(basic_tokenize(t))
        vocab = [w for w, c in counts.most_common() if c >= min_freq][: max_vocab - len(SPECIALS)]
        return cls(SPECIALS + vocab)

    # ---- encode / decode ---------------------------------------------------
    def encode(self, text: str, add_bos=False, add_eos=False, add_cls=False, max_len: int | None = None) -> List[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in basic_tokenize(text)]
        prefix = ([self.cls_id] if add_cls else []) + ([self.bos_id] if add_bos else [])
        suffix = [self.eos_id] if add_eos else []
        if max_len is not None:
            ids = ids[: max(0, max_len - len(prefix) - len(suffix))]
        return prefix + ids + suffix

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        out = []
        for i in ids:
            tok = self.itos[int(i)] if 0 <= int(i) < len(self.itos) else UNK
            if skip_special and tok in SPECIALS:
                if tok == EOS:
                    break
                continue
            out.append(tok)
        text = " ".join(out)
        return re.sub(r"\s+([.,;:!?%)])", r"\1", text).replace("( ", "(")

    # ---- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f)

    @classmethod
    def load(cls, path: str) -> "WordTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["itos"])
