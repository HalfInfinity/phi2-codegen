"""Evaluate pass@k on HumanEval-X (C++/Java/JS) and HumanEval (Python), 164 problems each.

Python is not trained on; it checks the tuned models did not lose Python ability.

Template: CodeGeeX HumanEval-X harness (program assembly) + OpenAI pass@k estimator.
Project parts: shared Instruct/Output prompt for all models, brace-aware truncation,
identical settings for base / SFT / SFT+DPO.

    python -m phi2code.eval_humanevalx --name base   --out results
    python -m phi2code.eval_humanevalx --name sft    --adapter runs/sft/final --out results
    python -m phi2code.eval_humanevalx --name dpo    --model runs/sft_merged --adapter runs/dpo/final --out results
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from phi2code import postprocess as pp
from phi2code.benchmarks import humanevalx
from phi2code.common import BASE_MODEL, EVAL_LANGS, completion_prompt
from phi2code.passk import mean_pass_at_k
from phi2code.programs import humanevalx_program
from phi2code.sandbox import execute_many


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--langs", nargs="+", default=list(EVAL_LANGS))
    ap.add_argument("--n", type=int, default=1, help="samples per problem (1 = greedy)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N problems")
    ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.n > 1 and args.temperature == 0:
        args.temperature = 0.8

    from phi2code.generation import generate, load_for_inference

    model, tok = load_for_inference(args.model, args.adapter, quantize=not args.no_quant)
    os.makedirs(args.out, exist_ok=True)
    summary = {"name": args.name, "model": args.model, "adapter": args.adapter,
               "n": args.n, "temperature": args.temperature}

    for lang in args.langs:
        rows = humanevalx(lang)[: args.limit]
        prompts = [completion_prompt(r["prompt"], lang) for r in rows]
        depths = [0 if lang == "python" else pp.brace_depth(r["prompt"], lang) for r in rows]

        def done(i, text):
            return pp.finished(text, lang, depths[i])

        gens = generate(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, num_return_sequences=args.n,
                        batch_size=args.batch_size, is_done=done)

        jobs, meta = [], []
        for r, samples in zip(rows, gens):
            for g in samples:
                body = pp.truncate(r["prompt"], g, lang)
                jobs.append((humanevalx_program(r["prompt"], body, r["test"], lang), lang))
                meta.append((r["task_id"], g, body))
        results = execute_many(jobs)

        per_task: dict[str, list[int]] = {}
        status = Counter()
        with open(os.path.join(args.out, f"{args.name}_{lang}_samples.jsonl"), "w", encoding="utf-8") as f:
            for (tid, raw, body), res in zip(meta, results):
                per_task.setdefault(tid, []).append(int(res.passed))
                status[res.status] += 1
                f.write(json.dumps({"task_id": tid, "raw": raw, "completion": body,
                                    "status": res.status, "stderr": res.stderr[-500:]}) + "\n")
        counts = [(len(v), sum(v)) for v in per_task.values()]
        summary[lang] = {
            "problems": len(rows),
            "pass@1": mean_pass_at_k(counts, 1),
            **({"pass@5": mean_pass_at_k(counts, 5), "pass@10": mean_pass_at_k(counts, 10)} if args.n >= 10 else {}),
            "status_counts": dict(status),
            "compile_error_rate": status["compile_error"] / max(1, len(results)),
        }
        print(lang, json.dumps(summary[lang]))

    with open(os.path.join(args.out, f"{args.name}_humanevalx.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
