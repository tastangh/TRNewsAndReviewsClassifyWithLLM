"""Optional HuggingFace LLM inference runner (lazy GPU dependencies)."""

from __future__ import annotations

import os

from tr_llm_classifier.config import BENCHMARK_LLMS, InferenceConfig
from tr_llm_classifier.prompts import PromptBuilder


class LLMClassificationRunner:
    """Runs batched prompt inference against a configured Turkish causal LLM."""

    def __init__(self, config: InferenceConfig) -> None:
        if config.model_key not in BENCHMARK_LLMS:
            raise ValueError(f"Unknown model_key '{config.model_key}'. Choose from {list(BENCHMARK_LLMS)}")
        self.config = config
        self.model_id = BENCHMARK_LLMS[config.model_key]

    def generate(self, texts: list[str]) -> list[str]:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "LLM inference requires optional dependencies: pip install -e '.[llm]'"
            ) from exc

        token = os.getenv(self.config.hf_token_env)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            token=token,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        template = PromptBuilder.build(self.config.dataset, self.config.shots)
        prompts = [PromptBuilder.render(template, t) for t in texts]
        outputs: list[str] = []
        for idx in range(0, len(prompts), self.config.batch_size):
            batch = prompts[idx : idx + self.config.batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=self.config.max_new_tokens, do_sample=False)
            outputs.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
        return outputs
