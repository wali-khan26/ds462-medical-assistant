"""
Prompt templates. Phase 3 imports build_messages() so the fine-tuning data uses EXACTLY the
same format the RAG pipeline uses at inference time (train/inference prompt parity).
"""
from __future__ import annotations

from .config import INSUFFICIENT

SYSTEM_PROMPT = f"""You are a patient-safe health information assistant. You answer ONLY from the CONTEXT passages, which come from public WHO health guidance.
Rules:
1. Use only facts stated in the context. Do not add outside knowledge.
2. End every sentence with the ID of the passage that supports it in square brackets, for example [Doc3_Chunk2]. Use only IDs that appear in the context.
3. If the context does not contain the answer, reply exactly: "{INSUFFICIENT}"
4. Never diagnose the user and never recommend a specific medicine, dose or treatment change for a person. Politely refuse and advise seeing a healthcare professional.
5. Answer in 2-5 short sentences of plain language."""


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['chunk_id']}] ({c['title']} > {c['section']})\n{c['text']}" for c in chunks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    user = f"CONTEXT:\n{format_context(chunks)}\n\nQUESTION: {question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
