"""Keep HumanEval-X out of training data.

An example is dropped if it shares any whitespace-token 10-gram with a HumanEval-X
prompt/solution (any language) or mentions a distinctive HumanEval function name
(e.g. `has_close_elements`, `hasCloseElements`).
"""
from __future__ import annotations

import re

N = 10
_TOKEN = re.compile(r"\w+|[^\w\s]")
_FN = {
    "cpp": re.compile(r"^[\w:<>,\s\*&]+?\b(\w+)\s*\(", re.M),
    "java": re.compile(r"public\s+[\w<>\[\],\s]+?\b(\w+)\s*\(", re.M),
    "js": re.compile(r"const\s+(\w+)\s*=", re.M),
    "python": re.compile(r"^def\s+(\w+)\s*\(", re.M),
}


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    t = tokens(text)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def _distinctive(name: str) -> bool:
    # Short/generic names ("add", "main", "solve") would wipe out unrelated data.
    return len(name) >= 8 and ("_" in name or any(c.isupper() for c in name[1:]))


class Decontaminator:
    def __init__(self, benchmark_rows: list[dict]):
        """benchmark_rows: dicts with `prompt`, `canonical_solution`, `declaration`, `lang`."""
        self.grams: set[tuple[str, ...]] = set()
        self.names: set[str] = set()
        for row in benchmark_rows:
            self.grams |= ngrams(row["prompt"] + "\n" + row.get("canonical_solution", ""))
            m = _FN.get(row["lang"])
            for name in (m.findall(row.get("declaration", "")) if m else []):
                if _distinctive(name):
                    self.names.add(name.lower())
        self._name_re = re.compile(r"\b(" + "|".join(map(re.escape, sorted(self.names))) + r")\b", re.I) \
            if self.names else None

    def reason(self, text: str) -> str | None:
        if self._name_re and self._name_re.search(text):
            return "function_name"
        if ngrams(text) & self.grams:
            return "ngram"
        return None

    @classmethod
    def from_humanevalx(cls, langs=("cpp", "java", "js", "python")) -> "Decontaminator":
        from phi2code.benchmarks import humanevalx

        rows = [{**r, "lang": lang} for lang in langs for r in humanevalx(lang)]
        return cls(rows)
