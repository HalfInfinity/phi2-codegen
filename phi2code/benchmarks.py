"""Benchmark loaders.

THUDM/humaneval-x is a *script* dataset, which `datasets>=4` no longer executes,
so we read its jsonl.gz files straight from the Hub.
"""
from __future__ import annotations

import gzip
import json

HEX_FILES = {lang: f"data/{lang}/data/humaneval.jsonl" for lang in ("cpp", "java", "js", "python")}


def humanevalx(lang: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("THUDM/humaneval-x", HEX_FILES[lang], repo_type="dataset")
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 164, f"expected 164 {lang} problems, got {len(rows)}"
    return rows


def multipl_e_mbpp(lang: str) -> list[dict]:
    """MBPP translated by MultiPL-E. Training-side only (pair generation) - never HumanEval."""
    from datasets import load_dataset

    import re

    rows = list(load_dataset("nuprl/MultiPL-E", f"mbpp-{lang}", split="test"))
    if lang == "java":
        # Every prompt imports org.javatuples.*; only problems that *use* a tuple type need
        # the jar. Drop those, and strip the unused import from the rest.
        tuple_use = re.compile(r"\b(Unit|Pair|Triplet|Quartet|Quintet|Sextet|Septet|Octet|Ennead|Decade)\s*<")
        rows = [{**r, "prompt": re.sub(r"import org\.javatuples\.\*;\n?", "", r["prompt"])}
                for r in rows if not tuple_use.search(r["prompt"] + r["tests"])]
    return rows
