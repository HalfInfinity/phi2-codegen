"""Glue prompt + completion + tests into a runnable program (HumanEval-X and MultiPL-E)."""
from __future__ import annotations

# Subset of CodeGeeX's IMPORT_HELPER["cpp"] (boost dropped - not needed by the tests we run).
CPP_HEADERS = [
    "#include<stdlib.h>", "#include<algorithm>", "#include<cmath>", "#include<math.h>",
    "#include<numeric>", "#include<stdio.h>", "#include<vector>", "#include<set>",
    "#include<map>", "#include<queue>", "#include<stack>", "#include<list>", "#include<deque>",
    "#include<string>", "#include<climits>", "#include<cstring>", "#include<iostream>",
    "#include<sstream>", "#include<cassert>", "#include<unordered_map>", "#include<unordered_set>",
]


def humanevalx_program(prompt: str, completion: str, test: str, lang: str) -> str:
    if lang == "cpp":
        headers = "\n".join(h for h in CPP_HEADERS if h not in prompt)
        return f"{headers}\nusing namespace std;\n{prompt}{completion}\n{test}\n"
    if lang == "js":
        # HumanEval-X JS tests use console.assert, which only LOGS in Node and never fails.
        # Without this, every program "passes" (caught by scripts/validate_harness.py).
        strict = ("console.assert = (cond, ...msg) => { if (!cond) throw new Error("
                  "'Assertion failed' + (msg.length ? ': ' + msg.join(' ') : '')); };\n")
        # JavaScript/32, /119, /151 define `const testX = () => {...}` but never call it.
        import re

        m = re.search(r"const\s+(test\w*)\s*=\s*\(\)\s*=>", test)
        if m and re.search(rf"\b{m.group(1)}\s*\(\s*\)\s*;?\s*$", test.strip()) is None:
            test = test.rstrip() + f"\n{m.group(1)}()\n"
        return f"{strict}{prompt}{completion}\n{test}\n"
    if lang == "java":
        return f"{prompt}{completion}\n{test}\n"
    if lang == "python":  # test defines check() and ends with check(entry_point)
        return f"{prompt}{completion}\n\n{test}\n"
    raise ValueError(lang)


def multipl_e_program(prompt: str, completion: str, tests: str) -> str:
    return f"{prompt}{completion}{tests}"


def mbpp_balanced(prompt: str, generation: str, tests: str, lang: str) -> tuple[str, str]:
    """MultiPL-E problem judged with brace-balanced truncation.

    MultiPL-E tests open by closing the function (`}` for C++, `    }` for Java). We strip
    that brace, stop the body at the depth the remaining tests expect, and return
    (program_to_execute, training_text). training_text closes every open brace so DPO
    responses look exactly like HumanEval-X completions.
    """
    from phi2code.postprocess import brace_depth, truncate_balanced

    t = tests
    if t.lstrip().startswith("}"):
        t = t.lstrip()[1:]
    stop_depth = max(0, -brace_depth(t, lang))  # braces the remaining tests close themselves
    body = truncate_balanced(prompt, generation, lang, stop_depth=stop_depth)
    return prompt + body + t, body + "}\n" * stop_depth
