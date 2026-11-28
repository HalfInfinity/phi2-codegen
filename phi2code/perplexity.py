"""In-domain perplexity on held-out SFT completions (code tokens only).

PPL = exp(sum NLL over completion tokens / number of completion tokens).
Template: HF docs "Perplexity of fixed-length models" (no striding needed: examples <= 1024 tokens).
Caveat for interviews: part of the drop after SFT is format learning, hence "in-domain".

    python -m phi2code.perplexity --name base --data data/sft
    python -m phi2code.perplexity --name sft  --data data/sft --adapter runs/sft/final
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--model", default="microsoft/phi-2")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    from datasets import load_from_disk

    from phi2code.generation import load_for_inference

    model, tok = load_for_inference(args.model, args.adapter)
    val = load_from_disk(args.data)["test"]
    val = val.select(range(min(args.limit, len(val))))

    nll, ntok, by_lang = 0.0, 0, {}
    for ex in val:
        p_ids = tok(ex["prompt"]).input_ids
        c_ids = tok(ex["completion"], add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + c_ids], device=model.device)
        labels = ids.clone()
        labels[:, : len(p_ids)] = -100  # score the code only
        loss = model(input_ids=ids, labels=labels).loss.float().item()
        n = len(c_ids)
        nll += loss * n
        ntok += n
        l = by_lang.setdefault(ex["lang"], [0.0, 0])
        l[0] += loss * n
        l[1] += n

    res = {"name": args.name, "examples": len(val), "tokens": ntok, "ppl": math.exp(nll / ntok),
           "ppl_by_lang": {k: math.exp(a / b) for k, (a, b) in by_lang.items()}}
    print(json.dumps(res, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.name}_perplexity.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
