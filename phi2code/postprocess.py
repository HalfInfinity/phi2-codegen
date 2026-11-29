"""Turn a raw generation into a function body that can be glued onto the prompt.

Two protocols:
* HumanEval-X (CodeGeeX tests start with a fresh `int main` / `public class Main`):
  scan prompt+generation with a small lexer that skips strings and comments, and cut the
  generation the moment the braces opened by the prompt are closed. Missing braces are
  appended, so an unfinished function fails its tests instead of breaking the parser.
* MultiPL-E (tests begin by closing the function themselves): cut at the dataset's
  own `stop_tokens`, exactly like the MultiPL-E harness.
"""
from __future__ import annotations

# Things the model writes once it has "left" the code (format leakage after SFT).
GLOBAL_STOPS = ["<|endoftext|>", "\nInstruct:", "\nOutput:", "\n```", "\nExercise", "\n# Test"]


def cut_at_stops(text: str, stops: list[str]) -> str:
    idx = min((i for s in stops if (i := text.find(s)) != -1), default=len(text))
    return text[:idx]


def _skip_comment_or_string(code: str, i: int, lang: str) -> int | None:
    """If a comment/string starts at i, return the index just past it, else None."""
    n = len(code)
    ch, nxt = code[i], code[i + 1] if i + 1 < n else ""
    if ch == "/" and nxt == "/":
        j = code.find("\n", i)
        return n if j == -1 else j
    if ch == "/" and nxt == "*":
        j = code.find("*/", i + 2)
        return n if j == -1 else j + 2
    if ch in "\"'":
        j = i + 1
        while j < n and code[j] != ch and code[j] != "\n":
            j += 2 if code[j] == "\\" else 1
        return min(j + 1, n)
    if ch == "`" and lang == "js":
        j = i + 1
        while j < n and code[j] != "`":
            if code[j] == "\\":
                j += 2
            elif code.startswith("${", j):
                _, j = _scan(code, lang, start=j + 2, depth=1, stop_at_zero=True)
            else:
                j += 1
        return min(j + 1, n)
    return None


def _scan(code: str, lang: str, start: int = 0, depth: int = 0,
          stop_at_zero: bool = False) -> tuple[int, int]:
    """Return (final_depth, index). With stop_at_zero, index is just past the closing brace."""
    i, n = start, len(code)
    while i < n:
        skip = _skip_comment_or_string(code, i, lang)
        if skip is not None:
            i = skip
            continue
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if stop_at_zero and depth <= 0:
                return depth, i + 1
        i += 1
    return depth, n


def brace_depth(code: str, lang: str) -> int:
    return _scan(code, lang)[0]


def truncate_balanced(prompt: str, generation: str, lang: str, stop_depth: int = 0) -> str:
    """Cut once the depth falls to `stop_depth` (0 = close everything the prompt opened)."""
    gen = cut_at_stops(generation, GLOBAL_STOPS)
    open_depth = brace_depth(prompt, lang) - stop_depth
    depth, cut = _scan(gen, lang, depth=open_depth, stop_at_zero=True)
    body = gen[:cut]
    if depth > 0:  # generation ended before closing everything
        body = body.rstrip() + "\n" + "}\n" * depth
    return body + "\n"


def truncate_multipl_e(generation: str, stop_tokens: list[str]) -> str:
    return cut_at_stops(generation, list(stop_tokens) + GLOBAL_STOPS)


# Python has no braces: use the Codex/HumanEval stop sequences (a new top-level statement).
PY_STOPS = ["\ndef ", "\nclass ", "\nif ", "\nprint(", "\n#", "\nassert ", "\n@"]


def truncate(prompt: str, generation: str, lang: str) -> str:
    """HumanEval-X truncation for any supported language."""
    if lang == "python":
        return cut_at_stops(generation, PY_STOPS + GLOBAL_STOPS).rstrip() + "\n"
    return truncate_balanced(prompt, generation, lang)


def finished(text: str, lang: str, prompt_depth: int) -> bool:
    """Early-stopping test during generation (same rule as `truncate`)."""
    if any(s in text for s in GLOBAL_STOPS):
        return True
    if lang == "python":
        return any(s in text for s in PY_STOPS)
    return _scan(text, lang, depth=prompt_depth, stop_at_zero=True)[0] <= 0
