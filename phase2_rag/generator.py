"""Open-weights LLM wrapper (Qwen2.5 / Llama-3.2 / Phi-3), optionally with a Phase 3 LoRA adapter."""
from __future__ import annotations

import torch

from .config import RAGConfig


def dtype_kwargs(dtype) -> dict:
    """transformers >= 4.56 renamed `torch_dtype` to `dtype`; support both."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


class LLM:
    def __init__(self, cfg: RAGConfig, adapter_path: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.llm)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"device_map": "auto"}
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs.update(dtype_kwargs(torch.float16 if torch.cuda.is_available() else torch.float32))
        self.model = AutoModelForCausalLM.from_pretrained(cfg.llm, **kwargs)
        adapter_path = adapter_path or cfg.adapter_path
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            print(f"Loaded LoRA adapter from {adapter_path}")
        self.model.eval()
        self.adapter_path = adapter_path

    @torch.no_grad()
    def generate(self, messages: list[dict], max_new_tokens: int | None = None) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.cfg.max_new_tokens, do_sample=False,
                                  repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
