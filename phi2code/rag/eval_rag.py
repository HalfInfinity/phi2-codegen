"""Compare fixed-size vs AST chunking on a real repository.

    # CPU only: fragmentation + retrieval recall@k
    python -m phi2code.rag.eval_rag --repo path/to/repo --name myrepo
    # GPU: also hallucinated identifiers for no-RAG / fixed / AST context
    python -m phi2code.rag.eval_rag --repo path/to/repo --name myrepo --generate \
        --model runs/sft_merged --adapter runs/dpo/final --n-targets 60

Queries: by default, every function with a doc comment becomes a query (the comment text),
and that comment is blanked out of the indexed code so retrieval can't just match the
comment verbatim. Or pass --queries file.jsonl with {"query", "path", "line"} rows
(`line` = any line inside the target function).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from phi2code.rag.chunkers import ast_chunks, definitions, fixed_chunks, iter_repo
from phi2code.rag.metrics import (clean_comment, doc_comment, fragmentation, hallucinations,
                                  recall_at_k, summarize)
from phi2code.rag.store import DEFAULT_EMBEDDER, CodeIndex, Embedder, build_context

PP_LANG = {"cpp": "cpp", "java": "java", "javascript": "js", "python": "python"}
NAMES = {"cpp": "C++", "java": "Java", "javascript": "JavaScript", "python": "Python"}


def blank(src: bytes, a: int, b: int) -> bytes:
    """Replace src[a:b] with spaces, keeping newlines so line numbers don't move."""
    return src[:a] + bytes(c if c == 10 else 32 for c in src[a:b]) + src[b:]


def line_byte(src: bytes, line: int) -> int:
    pos = 0
    for _ in range(line - 1):
        pos = src.index(b"\n", pos) + 1
    return pos


def innermost(defs, path, line):
    c = [d for d in defs if d.kind == "function" and d.path == path and d.start_line <= line <= d.end_line]
    return min(c, key=lambda d: d.end_line - d.start_line) if c else None


def chunk_all(sources, method, budget):
    fn = ast_chunks if method == "ast" else fixed_chunks
    return [c for rel, lang, src in sources for c in fn(src, lang, rel, budget)]


def python_body(gen: str, sig: str) -> str:
    indent = len(sig.splitlines()[0]) - len(sig.splitlines()[0].lstrip())
    keep = []
    for line in gen.splitlines():
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        keep.append(line)
    return "\n".join(keep) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--budget", type=int, default=1500, help="max characters per chunk (both chunkers)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    ap.add_argument("--queries", default=None)
    ap.add_argument("--exclude", nargs="*", default=[], help="globs, e.g. '*_test.cc' 'benchmarks/*'")
    ap.add_argument("--min-query-words", type=int, default=4)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--model", default="microsoft/phi-2")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n-targets", type=int, default=60)
    ap.add_argument("--max-context-tokens", type=int, default=800)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name = args.name or os.path.basename(os.path.abspath(args.repo))
    random.seed(args.seed)

    sources = list(iter_repo(args.repo, exclude=args.exclude))
    defs = [d for rel, lang, src in sources for d in definitions(src, lang, rel)]
    src_of = {rel: (lang, src) for rel, lang, src in sources}
    report = {"repo": name, "files": len(sources), "definitions": len(defs), "budget_chars": args.budget}

    # ---- 1. fragmentation (original sources)
    fits = lambda d: d.end_byte - d.start_byte <= args.budget  # noqa: E731
    report["fragmentation"] = {m: fragmentation(chunk_all(sources, m, args.budget), defs, fits)
                               for m in ("fixed", "ast")}
    print(json.dumps(report["fragmentation"], indent=2))

    # ---- 2. queries + masked sources
    masked = {rel: src for rel, (lang, src) in src_of.items()}
    queries = []
    if args.queries:
        for line in open(args.queries, encoding="utf-8"):
            q = json.loads(line)
            d = innermost(defs, q["path"], q["line"])
            if d:
                queries.append({"query": q["query"], "path": d.path, "start": d.start_line, "def": d})
    else:
        for d in defs:
            if d.kind != "function":
                continue
            lines = src_of[d.path][1].decode("utf-8", "replace").splitlines()
            text, a, b = doc_comment(lines, d)
            q = clean_comment(text)
            if len(q.split()) < args.min_query_words:
                continue
            if a:  # blank the comment block above the function
                s = masked[d.path]
                masked[d.path] = blank(s, line_byte(s, a), line_byte(s, b + 1) if b < len(lines) else len(s))
            else:  # python docstring inside the body
                s = masked[d.path]
                seg = s[d.start_byte:d.end_byte]
                m = re.search(rb'("""|\'\'\').+?\1', seg, re.S)
                if m:
                    masked[d.path] = blank(s, d.start_byte + m.start(), d.start_byte + m.end())
            queries.append({"query": q, "path": d.path, "start": d.start_line, "def": d})
    report["queries"] = len(queries)
    print(f"{len(queries)} queries")

    msources = [(rel, src_of[rel][0], masked[rel]) for rel in src_of]
    embedder = Embedder(args.embedder)
    indexes = {m: CodeIndex(chunk_all(msources, m, args.budget), embedder, name=f"{name}_{m}")
               for m in ("fixed", "ast")}
    if queries:
        key = {(q["path"], q["def"].name, q["start"]): q["def"] for q in queries}
        qs = [{"query": q["query"], "path": q["path"], "symbol": (q["def"].name, q["start"])} for q in queries]
        bykey = {(p, (n, s)): d for (p, n, s), d in key.items()}
        report["retrieval"] = {m: recall_at_k(idx, qs, bykey, ks=(1, 3, args.k)) for m, idx in indexes.items()}
        print(json.dumps(report["retrieval"], indent=2))
    else:
        print("no doc-commented functions found; pass --queries to measure recall")

    # ---- 3. hallucinated identifiers (GPU)
    if args.generate:
        from phi2code import postprocess as pp
        from phi2code.generation import generate, load_for_inference

        model, tok = load_for_inference(args.model, args.adapter)
        repo_ids = set()
        for _, (_, src) in src_of.items():
            repo_ids |= set(re.findall(r"[A-Za-z_]\w*", src.decode("utf-8", "replace")))
        cands = [d for d in defs if d.kind == "function" and d.body_byte > 0 and fits(d)
                 and d.end_line - d.start_line >= 3]
        targets = random.sample(cands, min(args.n_targets, len(cands)))
        report["generation"] = {}
        samples = []
        for cond in ("none", "fixed", "ast"):
            prompts, sigs = [], []
            for d in targets:
                lang, src = src_of[d.path]
                sig = masked[d.path][d.start_byte:d.body_byte].decode("utf-8", "replace")
                doc = clean_comment(doc_comment(src.decode("utf-8", "replace").splitlines(), d)[0])
                ctx = ""
                if cond != "none":
                    hits = indexes[cond].search(f"{doc}\n{sig}", k=args.k,
                                                exclude=(d.path, d.start_line, d.end_line))
                    ctx = build_context(hits, args.max_context_tokens, tok)
                head = f"Relevant code from the repository:\n{ctx}\n" if ctx else ""
                prompts.append(
                    f"Instruct: You are working in a {NAMES[lang]} codebase.\n{head}"
                    f"Complete the following {NAMES[lang]} function, reusing the codebase's existing "
                    f"classes and functions where appropriate.\n{sig}\nOutput:\n{sig}")
                sigs.append((d, lang, sig, prompts[-1]))
            gens = generate(model, tok, prompts, max_new_tokens=384, batch_size=4)
            rows = []
            for (d, lang, sig, prompt), (g,) in zip(sigs, gens):
                pl = PP_LANG[lang]
                body = python_body(g, sig) if pl == "python" else pp.truncate_balanced(sig, g, pl)
                h = hallucinations(body, lang, repo_ids, prompt)
                rows.append(h)
                samples.append({"cond": cond, "path": d.path, "function": d.name, "body": body, **h})
            report["generation"][cond] = summarize(rows)
            print(cond, json.dumps(report["generation"][cond]))
        with open(os.path.join(args.out, f"rag_{name}_samples.jsonl"), "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"rag_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
