"""Shared constants, prompt templates and model loading.

Template parts (BitsAndBytesConfig / LoraConfig) follow the PEFT + TRL docs.
Project decisions: fp16-vs-bf16 auto-detection (T4 has no bf16; upstream hard-coded bf16),
LoRA on all six Phi-2 linear layers, one prompt template shared by SFT, pair generation and eval.
"""
from __future__ import annotations

import torch

BASE_MODEL = "microsoft/phi-2"
LANGS = ("cpp", "java", "js")          # trained languages
EVAL_LANGS = LANGS + ("python",)       # python = HumanEval (regression check, not trained)
LANG_NAMES = {"cpp": "C++", "java": "Java", "js": "JavaScript", "python": "Python"}

# Phi-2 linear layers (transformers' native PhiForCausalLM naming).
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
EXPECTED_TRAINABLE_R16 = 23_592_960  # 16 * sum(d_in + d_out) * 32 layers; see README


# ---------------------------------------------------------------- prompts
def sft_prompt(instruction: str) -> str:
    """Phi-2's official QA format. The completion is the code that follows."""
    return f"Instruct: {instruction.strip()}\nOutput:\n"


def completion_prompt(code_prefix: str, lang: str) -> str:
    """Used for HumanEval-X eval and MBPP pair generation.

    The code prefix is repeated after `Output:` so the model *continues* the function.
    That keeps base Phi-2 and the tuned models on an identical prompt (fair comparison).
    """
    return (
        f"Instruct: Complete the following {LANG_NAMES[lang]} code.\n"
        f"{code_prefix.rstrip()}\nOutput:\n{code_prefix}"
    )


# ---------------------------------------------------------------- dtype / quant
def compute_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32  # CPU smoke tests only
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def bnb_config():
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype(),
    )


def lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.05):
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )


def load_tokenizer(name: str = BASE_MODEL):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        # pad == eos is safe here ONLY because we use completion-only loss with an
        # attention-mask-based collator; EOS at the end of a completion is still learned.
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str = BASE_MODEL, quantize: bool = True, for_training: bool = True):
    from transformers import AutoModelForCausalLM

    if quantize and not torch.cuda.is_available():
        print("WARNING: no CUDA - loading without 4-bit quantization (smoke-test mode)")
        quantize = False
    kwargs = dict(torch_dtype=compute_dtype(), device_map={"": 0} if torch.cuda.is_available() else None)
    if quantize:
        kwargs["quantization_config"] = bnb_config()
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.config.use_cache = not for_training
    if quantize and for_training:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model


def trainable_breakdown(model) -> dict[str, int]:
    """Per-module trainable counts; total must equal EXPECTED_TRAINABLE_R16 for r=16."""
    from collections import Counter

    c: Counter[str] = Counter()
    for name, p in model.named_parameters():
        if p.requires_grad:
            parts = name.split(".")
            mod = next((x for x in parts if x in LORA_TARGETS), "other")
            c[mod] += p.numel()
    return dict(c)


def last_checkpoint(out_dir: str):
    """Newest `checkpoint-*` in out_dir (to resume after a Colab disconnect), else None."""
    import os

    from transformers.trainer_utils import get_last_checkpoint

    if not os.path.isdir(out_dir):
        return None
    ckpt = get_last_checkpoint(out_dir)
    if ckpt:
        print(f"RESUMING from {ckpt}", flush=True)
    return ckpt
