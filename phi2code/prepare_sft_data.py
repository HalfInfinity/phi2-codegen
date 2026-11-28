"""Build the SFT dataset: Magicoder-OSS-Instruct-75K -> C++/Java/JS, code-only, decontaminated.

Fixes vs. upstream: upstream read `example['instruction']` from a dataset that only had a
`text` column. Here we print the schema and map the real columns (`problem`, `solution`, `lang`).

    python -m phi2code.prepare_sft_data --out data/sft
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from phi2code.common import BASE_MODEL, load_tokenizer, sft_prompt
from phi2code.decontam import Decontaminator

SOURCE = "ise-uiuc/Magicoder-OSS-Instruct-75K"
LANG_MAP = {"cpp": "cpp", "c++": "cpp", "java": "java", "javascript": "js", "js": "js"}
FENCE = re.compile(r"```[\w+#-]*\n(.*?)```", re.S)


def extract_code(solution: str) -> str | None:
    """Longest fenced block = the code. Prose-only answers are dropped (we train code output)."""
    blocks = [b.strip("\n") for b in FENCE.findall(solution)]
    blocks = [b for b in blocks if len(b.strip()) > 20]
    return max(blocks, key=len) if blocks else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--include-ts", action="store_true", help="also map typescript -> js")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import Dataset, load_dataset

    if args.include_ts:
        LANG_MAP["typescript"] = "js"
    ds = load_dataset(SOURCE, split="train")
    print("schema:", ds.features)
    print("lang counts (top 15):", Counter(ds["lang"]).most_common(15))

    tok = load_tokenizer(BASE_MODEL)
    dec = Decontaminator.from_humanevalx()
    print(f"decontam index: {len(dec.grams)} 10-grams, {len(dec.names)} function names")

    stats, rows = Counter(), []
    for ex in ds:
        lang = LANG_MAP.get(str(ex["lang"]).lower())
        if lang is None:
            continue
        stats[f"{lang}/seen"] += 1
        code = extract_code(ex["solution"])
        if code is None:
            stats[f"{lang}/no_code_block"] += 1
            continue
        why = dec.reason(ex["problem"] + "\n" + code)
        if why:
            stats[f"{lang}/contaminated_{why}"] += 1
            continue
        prompt, completion = sft_prompt(ex["problem"]), code + "\n" + tok.eos_token
        if len(tok(prompt + completion).input_ids) > args.max_len:
            stats[f"{lang}/too_long"] += 1
            continue
        rows.append({"prompt": prompt, "completion": completion, "lang": lang})
        stats[f"{lang}/kept"] += 1

    for k in sorted(stats):
        print(f"{k:32s} {stats[k]}")
    out = Dataset.from_list(rows).train_test_split(test_size=args.val_frac, seed=args.seed)
    out.save_to_disk(args.out)
    with open(f"{args.out}/stats.json", "w") as f:
        json.dump(dict(stats), f, indent=2)
    print(out)


if __name__ == "__main__":
    main()
