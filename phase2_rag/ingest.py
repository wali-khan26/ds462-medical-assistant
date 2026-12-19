"""
Ingestion: parse HTML/PDF -> clean section-aware blocks -> overlapping chunks with metadata.

Each chunk record (one JSON line in artifacts/chunks.jsonl):
    {"chunk_id": "Doc3_Chunk7", "doc_id": "Doc3", "slug": "who_dengue", "title": "Dengue and severe dengue",
     "section": "Symptoms", "page": 1, "text": "...", "embed_text": "Dengue and severe dengue | Symptoms\n..."}

    python -m phase2_rag.ingest [--chunk_words 180 --overlap_words 40]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import ARTIFACTS, MANIFEST, RAW_DIR, RAGConfig

STOP_HEADINGS = re.compile(r"^(related|references|more (on|about)|see also|fact sheets|subscribe|"
                           r"news|feature stories|publications|share|footnotes?)\b", re.I)


@dataclass
class Block:
    section: str
    page: int
    text: str


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_text(t: str) -> str:
    t = t.replace(" ", " ").replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"').replace("ﬁ", "fi").replace("ﬂ", "fl")
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)          # de-hyphenate PDF line breaks
    t = re.sub(r"\[\d+(,\s*\d+)*\]", "", t)         # strip numeric reference markers like [12]
    t = re.sub(r"\s+", " ", t)
    return t.strip()


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def parse_html(path: Path) -> list[Block]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg", "button"]):
        tag.decompose()
    # choose the container with the most paragraph text (robust to site templates)
    candidates = soup.find_all(["article", "main"]) or [soup.body or soup]
    root = max(candidates, key=lambda c: sum(len(p.get_text()) for p in c.find_all("p")))

    blocks, section, started = [], "Overview", False
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        txt = clean_text(el.get_text(" "))
        if not txt:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            if STOP_HEADINGS.match(txt):
                if started:
                    break
                continue
            section, started = txt[:80], True
            continue
        if el.name == "li" and el.find("p"):     # avoid double counting <li><p>..</p></li>
            continue
        if len(txt) < 25 and el.name == "li":     # menu items / tags
            continue
        started = True
        blocks.append(Block(section, 1, ("- " if el.name == "li" else "") + txt))
    return blocks


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def parse_pdf(path: Path) -> list[Block]:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:
        import fitz
    doc = fitz.open(path)
    pages = []
    for pno, page in enumerate(doc, start=1):
        lines = []
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                text = "".join(s["text"] for s in l["spans"]).strip()
                if text:
                    size = max(s["size"] for s in l["spans"])
                    bold = any("bold" in s["font"].lower() for s in l["spans"])
                    lines.append((text, size, bold))
        pages.append(lines)
    if not any(pages):
        print(f"  ! {path.name}: no extractable text (scanned PDF? run OCR first)")
        return []
    # repeated header/footer lines (appear on > 50% of pages) and bare page numbers are removed
    freq = Counter(t for lines in pages for t, _, _ in set(lines))
    boiler = {t for t, c in freq.items() if len(pages) > 2 and c > 0.5 * len(pages)}
    body = sorted(s for lines in pages for _, s, _ in lines)
    body_size = body[len(body) // 2] if body else 10

    blocks, section, buf = [], "Overview", []
    def flush(p):
        if buf:
            blocks.append(Block(section, p, clean_text("\n".join(buf))))
            buf.clear()
    for pno, lines in enumerate(pages, start=1):
        for text, size, bold in lines:
            if text in boiler or re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", text, re.I):
                continue
            is_heading = (size >= 1.15 * body_size or (bold and size >= body_size)) and len(text) < 90 \
                and not text.endswith((".", ",", ";"))
            if is_heading:
                flush(pno)
                section = clean_text(text)[:80]
            else:
                buf.append(text)
        flush(pno)  # never let a block cross a page boundary -> page metadata stays exact
    return blocks


# ---------------------------------------------------------------------------
# Chunking (section-aware, sentence-boundary, with overlap)
# ---------------------------------------------------------------------------
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(-])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def chunk_blocks(blocks: list[Block], chunk_words: int, overlap_words: int):
    """Group consecutive blocks of the SAME section (and page); never cross a section boundary."""
    groups: list[tuple[str, int, list[str]]] = []
    for b in blocks:
        if groups and groups[-1][0] == b.section and groups[-1][1] == b.page:
            groups[-1][2].extend(split_sentences(b.text))
        else:
            groups.append((b.section, b.page, split_sentences(b.text)))

    chunks = []
    for section, page, sents in groups:
        cur: list[str] = []
        for s in sents:
            if cur and len(" ".join(cur + [s]).split()) > chunk_words:
                chunks.append((section, page, " ".join(cur)))
                # overlap: carry the last sentences (up to overlap_words) into the next chunk
                carry, n = [], 0
                for prev in reversed(cur):
                    n += len(prev.split())
                    if n > overlap_words:
                        break
                    carry.insert(0, prev)
                cur = carry
            cur.append(s)
        if cur:
            chunks.append((section, page, " ".join(cur)))

    # merge tiny trailing chunks (< 25 words) into the previous chunk of the same section
    merged = []
    for c in chunks:
        if merged and len(c[2].split()) < 25 and merged[-1][0] == c[0]:
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + " " + c[2])
        else:
            merged.append(c)
    return merged


def build_chunks(cfg: RAGConfig, out_path: Path | None = None) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for d in manifest["documents"]:
        path = RAW_DIR / d.get("file", f"{d['slug']}.{d['type']}")
        if not path.exists():
            print(f"  - Doc{d['doc_num']} {d['slug']}: missing, skipped")
            continue
        blocks = parse_pdf(path) if path.suffix.lower() == ".pdf" else parse_html(path)
        doc_id = f"Doc{d['doc_num']}"
        for i, (section, page, text) in enumerate(chunk_blocks(blocks, cfg.chunk_words, cfg.overlap_words), start=1):
            records.append(dict(chunk_id=f"{doc_id}_Chunk{i}", doc_id=doc_id, slug=d["slug"], title=d["title"],
                                publisher=d.get("publisher", ""), url=d.get("url", ""), section=section, page=page,
                                text=text, embed_text=f"{d['title']} | {section}\n{text}"))
        print(f"  + {doc_id:<6} {d['slug']:<26} {len(blocks):>3} blocks -> "
              f"{sum(r['doc_id'] == doc_id for r in records):>3} chunks")
    out_path = out_path or ARTIFACTS / "chunks.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["text"].split()) for r in records] or [0]
    print(f"{len(records)} chunks | words/chunk min {min(lens)} median {sorted(lens)[len(lens)//2]} max {max(lens)} -> {out_path}")
    return records


def load_chunks(path: Path | None = None) -> list[dict]:
    with open(path or ARTIFACTS / "chunks.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_words", type=int, default=RAGConfig.chunk_words)
    ap.add_argument("--overlap_words", type=int, default=RAGConfig.overlap_words)
    a = ap.parse_args()
    build_chunks(RAGConfig(chunk_words=a.chunk_words, overlap_words=a.overlap_words))
