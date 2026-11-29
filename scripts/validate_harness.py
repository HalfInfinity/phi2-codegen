"""Sanity-check the judge on real benchmark data (no GPU needed).

HumanEval-X: every canonical solution must pass, both glued on raw and after our
brace-balanced truncation (which is what model outputs go through). An empty body must not pass.
MultiPL-E MBPP: has no reference solutions, so we check the format assumptions
`mbpp_balanced` relies on, and that a stub body never passes.

    python scripts/validate_harness.py [--langs cpp java js] [--skip-mbpp]
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phi2code import postprocess as pp  # noqa: E402
from phi2code.benchmarks import humanevalx, multipl_e_mbpp  # noqa: E402
from phi2code.programs import humanevalx_program, mbpp_balanced  # noqa: E402
from phi2code.sandbox import execute_many  # noqa: E402


def check_humanevalx(lang):
    rows = humanevalx(lang)
    jobs = []
    for r in rows:
        junk = "\n\ndef junk_after():\n    pass\n" if lang == "python" else "\nint junk_after(){}\n"
        trunc = pp.truncate(r["prompt"], r["canonical_solution"] + junk, lang)
        jobs += [(humanevalx_program(r["prompt"], r["canonical_solution"], r["test"], lang), lang),
                 (humanevalx_program(r["prompt"], trunc, r["test"], lang), lang),
                 (humanevalx_program(r["prompt"], pp.truncate(r["prompt"], "", lang), r["test"], lang), lang)]
    res = execute_many(jobs)
    raw, trunc, empty = res[0::3], res[1::3], res[2::3]
    fails = [(r["task_id"], a.status, b.status, (a.stderr or b.stderr)[-300:])
             for r, a, b in zip(rows, raw, trunc) if not (a.passed and b.passed)]
    return {
        "problems": len(rows),
        "canonical_raw_pass": sum(x.passed for x in raw),
        "canonical_truncated_pass": sum(x.passed for x in trunc),
        "empty_body_pass (want 0)": sum(x.passed for x in empty),
        "empty_body_status": dict(Counter(x.status for x in empty)),
    }, fails


STUB = {"cpp": "    return {};\n}\n", "java": "        return null;\n    }\n}\n", "js": "  return undefined;\n}\n"}


def check_mbpp(lang):
    rows = multipl_e_mbpp(lang)
    starts = Counter("starts_with_close" if r["tests"].lstrip().startswith("}") else "no_close" for r in rows)
    progs = [mbpp_balanced(r["prompt"], STUB[lang], r["tests"], lang) for r in rows]
    res = execute_many([(p, lang) for p, _ in progs])
    return {
        "problems": len(rows), "test_prefix": dict(starts),
        "stop_tokens_example": rows[0]["stop_tokens"],
        "stub_pass (want ~0)": sum(x.passed for x in res),
        "stub_status": dict(Counter(x.status for x in res)),
        "sample_stub_stderr": next((x.stderr[-300:] for x in res if x.status == "compile_error"), ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["cpp", "java", "js", "python"])
    ap.add_argument("--skip-mbpp", action="store_true")
    args = ap.parse_args()
    report = {}
    for lang in args.langs:
        s, fails = check_humanevalx(lang)
        report[f"humanevalx/{lang}"] = s
        print(lang, json.dumps(s))
        for f in fails[:8]:
            print("   FAIL", f)
        if not args.skip_mbpp and lang != "python":
            report[f"mbpp/{lang}"] = check_mbpp(lang)
            print(lang, "mbpp", json.dumps(report[f"mbpp/{lang}"]))
    os.makedirs("results", exist_ok=True)
    with open("results/harness_validation.json", "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
