"""Stage 2: execution-feedback preference pairs (the core contribution).

For every MultiPL-E MBPP problem (C++/Java/JS - never HumanEval):
  1. sample n completions from the SFT model (T=0.8),
  2. compile + run each against the problem's tests in the sandbox,
  3. chosen = passes; rejected = fails (compile errors preferred, they target "syntactic
     correctness"), keep problems with >=1 pass and >=1 fail.
Also writes repair.jsonl: (broken code + compiler/runtime error -> passing code) records
for the debugging task.

    python -m phi2code.gen_pairs --adapter runs/sft/final --out data/pairs
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from phi2code import postprocess as pp
from phi2code.benchmarks import multipl_e_mbpp
from phi2code.common import BASE_MODEL, LANG_NAMES, LANGS, completion_prompt, sft_prompt
from phi2code.programs import mbpp_balanced
from phi2code.sandbox import COMPILE_ERROR, execute_many

ORDER = {COMPILE_ERROR: 0, "failed": 1, "timeout": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter", required=True, help="SFT adapter")
    ap.add_argument("--langs", nargs="+", default=list(LANGS))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--pairs-per-problem", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="data/pairs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    from datasets import Dataset

    from phi2code.generation import generate, load_for_inference

    model, tok = load_for_inference(args.model, args.adapter)
    os.makedirs(args.out, exist_ok=True)
    pairs, repairs, stats = [], [], Counter()

    for lang in args.langs:
        cache = os.path.join(args.out, f"partial_{lang}.json")
        if os.path.exists(cache):  # finished in an earlier (disconnected) session
            with open(cache, encoding="utf-8") as f:
                part = json.load(f)
            pairs += part["pairs"]
            repairs += part["repairs"]
            stats.update(part["stats"])
            print(lang, "loaded from", cache, flush=True)
            continue
        n_pairs, n_repairs = len(pairs), len(repairs)
        rows = multipl_e_mbpp(lang)[: args.limit]
        prompts = [completion_prompt(r["prompt"], lang) for r in rows]
        depths = [pp.brace_depth(r["prompt"], lang) for r in rows]

        def done(i, text):
            return any(s in text for s in pp.GLOBAL_STOPS) or \
                pp._scan(text, lang, depth=depths[i], stop_at_zero=True)[0] <= 0

        gens = generate(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, num_return_sequences=args.n,
                        batch_size=args.batch_size, is_done=done)

        jobs, owners = [], []
        for pi, (r, samples) in enumerate(zip(rows, gens)):
            seen = set()
            for g in samples:
                prog, text = mbpp_balanced(r["prompt"], g, r["tests"], lang)
                if text.strip() in seen:  # identical samples carry no preference signal
                    continue
                seen.add(text.strip())
                jobs.append((prog, lang))
                owners.append((pi, text))
        results = execute_many(jobs)

        by_problem: dict[int, dict[str, list]] = {}
        for (pi, text), res in zip(owners, results):
            stats[f"{lang}/{res.status}"] += 1
            bucket = by_problem.setdefault(pi, {"pass": [], "fail": []})
            (bucket["pass"] if res.passed else bucket["fail"]).append((text, res))

        for pi, b in by_problem.items():
            if not b["pass"]:
                stats[f"{lang}/problems_all_fail"] += 1
                continue
            if not b["fail"]:
                stats[f"{lang}/problems_all_pass"] += 1
                continue
            stats[f"{lang}/problems_mixed"] += 1
            fails = sorted(b["fail"], key=lambda x: ORDER.get(x[1].status, 3))
            for k in range(min(args.pairs_per_problem, len(fails))):
                chosen = random.choice(b["pass"])[0]
                rejected, res = fails[k]
                pairs.append({"prompt": prompts[pi], "chosen": chosen, "rejected": rejected,
                              "lang": lang, "rejected_status": res.status, "problem": rows[pi]["name"]})
                repairs.append({
                    "prompt": sft_prompt(
                        f"The following {LANG_NAMES[lang]} code is wrong ({res.status}).\n"
                        f"{rows[pi]['prompt']}{rejected}\nError output:\n{res.stderr.strip()[-800:]}\n"
                        f"Write the corrected code."),
                    "completion": rows[pi]["prompt"] + chosen, "lang": lang, "problem": rows[pi]["name"]})
        lang_stats = {k: v for k, v in stats.items() if k.startswith(lang)}
        print(lang, lang_stats, flush=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump({"pairs": pairs[n_pairs:], "repairs": repairs[n_repairs:], "stats": lang_stats}, f)

    stats["pairs"] = len(pairs)
    stats.update({f"pairs_rejected_{k}": v for k, v in Counter(p["rejected_status"] for p in pairs).items()})
    print(json.dumps(stats, indent=2))
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(args.out, "repair.jsonl"), "w", encoding="utf-8") as f:
        for r in repairs:
            f.write(json.dumps(r) + "\n")
    # Split by *problem* so the eval pairs are for unseen problems.
    names = sorted({p["problem"] for p in pairs})
    random.shuffle(names)
    held = set(names[: max(1, len(names) // 20)])
    ds = {"train": [p for p in pairs if p["problem"] not in held],
          "test": [p for p in pairs if p["problem"] in held]}
    from datasets import DatasetDict, Features, Value

    if not pairs:
        print("WARNING: no preference pairs (no problem had both a pass and a fail)")
    feats = Features({k: Value("string") for k in
                      ("prompt", "chosen", "rejected", "lang", "rejected_status", "problem")})
    cols = lambda rows: {c: [r[c] for r in rows] for c in feats}  # noqa: E731 (works when empty)
    DatasetDict({k: Dataset.from_dict(cols(v), features=feats) for k, v in ds.items()}).save_to_disk(
        os.path.join(args.out, "dpo"))


if __name__ == "__main__":
    main()
