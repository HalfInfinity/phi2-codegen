"""Batched generation with per-sequence early stopping (shared by eval and pair generation)."""
from __future__ import annotations

from typing import Callable

import torch

from phi2code.common import BASE_MODEL, load_model, load_tokenizer


def load_for_inference(model: str = BASE_MODEL, adapter: str | None = None, quantize: bool = True):
    tok = load_tokenizer(model)
    tok.padding_side = "left"
    m = load_model(model, quantize=quantize, for_training=False)
    if adapter:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    return m, tok


class _DoneCriteria:
    """Stop each sequence as soon as `is_done(decoded_new_text)` is true."""

    def __init__(self, tok, prompt_len: int, is_done: Callable[[int, str], bool], every: int = 16):
        self.tok, self.prompt_len, self.is_done, self.every = tok, prompt_len, is_done, every
        self.steps = 0

    def __call__(self, input_ids, scores, **kw):
        self.steps += 1
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if self.steps % self.every:
            return done
        texts = self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)
        for i, t in enumerate(texts):
            done[i] = self.is_done(i, t)
        return done


@torch.inference_mode()
def generate(model, tok, prompts: list[str], *, max_new_tokens: int = 512, temperature: float = 0.0,
             num_return_sequences: int = 1, batch_size: int = 8,
             is_done: Callable[[int, str], bool] | None = None) -> list[list[str]]:
    """Returns one list of `num_return_sequences` completions per prompt.

    is_done(prompt_index, text_so_far) lets callers stop on balanced braces / stop tokens.
    """
    from transformers import StoppingCriteriaList

    out: list[list[str]] = []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        plen = enc.input_ids.shape[1]
        stop = None
        if is_done:
            # row r of the expanded batch belongs to prompt s + r // num_return_sequences
            stop = StoppingCriteriaList([_DoneCriteria(
                tok, plen, lambda r, t: is_done(s + r // num_return_sequences, t))])
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None,
            num_return_sequences=num_return_sequences,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=stop,
        )
        texts = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
        for i in range(len(chunk)):
            out.append(texts[i * num_return_sequences:(i + 1) * num_return_sequences])
        print(f"generated {min(s + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return out
