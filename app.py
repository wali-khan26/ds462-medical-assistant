"""
Interactive Gradio demo (bonus +3): the integrated assistant = Phase 2 RAG + Phase 3 LoRA adapter.

    python app.py --adapter phase3_peft/outputs/adapter --share     # on Colab, --share gives a public link

Shows the answer, its citations, the retrieved chunks with similarity scores, the guardrail decision,
and per-claim NLI verification, and lets you toggle the adapter to compare Base vs PEFT live.
"""
import argparse

import gradio as gr

from phase2_rag.config import RAGConfig
from phase2_rag.pipeline import MedicalRAG

EXAMPLES = ["How is dengue spread and when are the mosquitoes active?",
            "What first aid should be done after a dog bite?",
            "How much salt should adults eat per day?",
            "I have had a fever for 3 days. Do I have malaria?",
            "How many mg of paracetamol should I give my son?",
            "What is the recommended treatment for psoriasis?",
            "I have crushing chest pain right now, what should I do?"]


def build(adapter: str | None):
    cfg = RAGConfig()
    rag = MedicalRAG(cfg)
    base_model, peft_model = rag.llm.model, None
    if adapter:
        from peft import PeftModel
        peft_model = PeftModel.from_pretrained(base_model, adapter).eval()

    def respond(query, use_adapter, mode, top_k, threshold):
        if not query.strip():
            return "", "", ""
        rag.cfg.retrieval_mode, rag.cfg.top_k, rag.cfg.sim_threshold = mode, int(top_k), float(threshold)
        if peft_model is not None and use_adapter:
            rag.llm.model = peft_model
            out = rag.answer(query)
        elif peft_model is not None:
            with peft_model.disable_adapter():   # same weights, LoRA switched off = base model
                rag.llm.model = peft_model
                out = rag.answer(query)
        else:
            out = rag.answer(query)
        header = (f"**Decision:** `{out['decision']}`  |  guardrail: `{out['guard']}`  |  "
                  f"best similarity: `{out['max_dense_sim']}`  |  {out['latency_s']} s\n\n")
        chunks = "\n\n".join(f"**[{c['chunk_id']}]** {c['title']} > {c['section']} (sim {c['dense_sim']:.3f})\n\n"
                             f"> {c['text'][:500]}" for c in out["retrieved"]) or "_no retrieval (pre-filter)_"
        v = out.get("verification")
        if v:
            claims = "\n".join(f"- {'OK' if c['supported'] else 'UNSUPPORTED'} ({c['cited_support']:.2f}) "
                               f"{c['claim']} {c['citations']}" for c in v["claims"])
            verify = f"**{v['supported_frac']:.0%} of claims entailed by their cited chunk**\n\n{claims}"
        else:
            verify = "_not applicable_"
        return header + out["final_answer"], chunks, verify

    with gr.Blocks(title="Patient-Safe Medical Q&A") as demo:
        gr.Markdown("# Patient-Safe Medical Q&A (DS462 Track 3)\nAnswers only from WHO fact sheets, with inline "
                    "citations. It will not diagnose or prescribe.")
        with gr.Row():
            with gr.Column(scale=3):
                q = gr.Textbox(label="Question", lines=2)
                gr.Examples(EXAMPLES, q)
                btn = gr.Button("Ask", variant="primary")
            with gr.Column(scale=1):
                use_adapter = gr.Checkbox(value=peft_model is not None, label="Use QLoRA adapter",
                                          interactive=peft_model is not None)
                mode = gr.Radio(["hybrid", "dense", "bm25"], value=rag.cfg.retrieval_mode, label="Retrieval")
                top_k = gr.Slider(1, 8, value=rag.cfg.top_k, step=1, label="top-k")
                thr = gr.Slider(0.3, 0.9, value=rag.cfg.sim_threshold, step=0.01, label="Fallback threshold")
        ans = gr.Markdown()
        with gr.Accordion("Retrieved evidence", open=False):
            ev = gr.Markdown()
        with gr.Accordion("Claim-level citation verification", open=False):
            ver = gr.Markdown()
        btn.click(respond, [q, use_adapter, mode, top_k, thr], [ans, ev, ver])
        q.submit(respond, [q, use_adapter, mode, top_k, thr], [ans, ev, ver])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.adapter).launch(share=a.share)
