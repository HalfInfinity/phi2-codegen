"""Merge the SFT adapter into an fp16 Phi-2 so DPO's reference model is the *SFT* model.

Why: with `peft_config`, TRL's DPO reference = policy with adapters disabled. If the SFT
adapter were the trainable one, "adapters off" would be raw Phi-2, not the SFT model.
Merging first makes base == SFT, then DPO adds a fresh LoRA on top.

    python -m phi2code.merge_adapter --adapter runs/sft/final --out runs/sft_merged
"""
from __future__ import annotations

import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/phi-2")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Merge in fp16, NOT into 4-bit weights (merging into quantized weights adds rounding error).
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
