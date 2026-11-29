"""Build the SFT dataset: C++/Java/JS instruction -> code, decontaminated, balanced.

Sources (both instruction -> markdown answer with fenced code):
  * ise-uiuc/Magicoder-OSS-Instruct-75K   (problem/solution/lang) - C++ and Java only;
    it has no JavaScript (TypeScript only, whose type annotations don't run in Node).
  * m-a-p/CodeFeedback-Filtered-Instruction (query/answer/lang)  - C++, Java, JavaScript.

Fixes vs. upstream: upstream read `example['instruction']` from a dataset that only had a
`text` column. Here every source's real columns are mapped explicitly and the schema printed.

    python -m phi2code.prepare_sft_data --out data/sft
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

from phi2code.common import BASE_MODEL, load_tokenizer, sft_prompt
from phi2code.decontam import Decontaminator

SOURCES = [
    # (hub id, instruction column, answer column)
    ("ise-uiuc/Magicoder-OSS-Instruct-75K", "problem", "solution"),
    ("m-a-p/CodeFeedback-Filtered-Instruction", "query", "answer"),
]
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
    ap.add_argument("--max-per-lang", type=int, default=6000)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import Dataset, load_dataset

    tok = load_tokenizer(BASE_MODEL)
    dec = Decontaminator.from_humanevalx()
    print(f"decontam index: {len(dec.grams)} 13-grams ({dec.boilerplate} boilerplate ignored), "
          f"{len(dec.names)} function names")

    stats, rows, seen = Counter(), [], set()
    for hub_id, q_col, a_col in SOURCES:
        src = hub_id.split("/")[-1]
        ds = load_dataset(hub_id, split="train")
        print(src, "schema:", ds.features)
        for ex in ds:
            lang = LANG_MAP.get(str(ex["lang"]).lower())
            if lang is None:
                continue
            stats[f"{src}/{lang}/seen"] += 1
            key = re.sub(r"\s+", " ", ex[q_col]).strip().lower()
            if key in seen:
                stats[f"{src}/{lang}/duplicate"] += 1
                continue
            seen.add(key)
            code = extract_code(ex[a_col])
            if code is None:
                stats[f"{src}/{lang}/no_code_block"] += 1
                continue
            why = dec.reason(ex[q_col] + "\n" + code)
            if why:
                stats[f"{src}/{lang}/contaminated_{why}"] += 1
                stats[f"total/contaminated"] += 1
                continue
            prompt, completion = sft_prompt(ex[q_col]), code + "\n" + tok.eos_token
            if len(tok(prompt + completion).input_ids) > args.max_len:
                stats[f"{src}/{lang}/too_long"] += 1
                continue
            rows.append({"prompt": prompt, "completion": completion, "lang": lang, "source": src})

    # balance languages (Magicoder first, then CodeFeedback, randomly within each)
    random.seed(args.seed)
    random.shuffle(rows)
    rows.sort(key=lambda r: r["source"] != "Magicoder-OSS-Instruct-75K")
    kept, per = [], Counter()
    for r in rows:
        if per[r["lang"]] < args.max_per_lang:
            kept.append(r)
            per[r["lang"]] += 1
            stats[f"kept/{r['lang']}/{r['source']}"] += 1
    random.shuffle(kept)

    for k in sorted(stats):
        print(f"{k:60s} {stats[k]}")
    out = Dataset.from_list(kept).train_test_split(test_size=args.val_frac, seed=args.seed)
    out.save_to_disk(args.out)
    with open(f"{args.out}/stats.json", "w") as f:
        json.dump(dict(stats), f, indent=2)
    print(out)


if __name__ == "__main__":
    main()
