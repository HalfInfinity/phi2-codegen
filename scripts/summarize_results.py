"""Print every measured number in one place, straight from the result files.

    python scripts/summarize_results.py
Also writes results/SUMMARY.md, the source for the README tables. Missing files print as "-".
"""
import json
import math
import os


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def pct(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def num(x, f="{:.2f}"):
    return "-" if x is None else f.format(x)


lines = []
out = lines.append

out("## Pass@1 (greedy) and perplexity\n")
out("| Model | C++ | Java | JS | Python | mean C++/Java/JS | compile-err C++/Java/JS | in-domain PPL |")
out("|---|---|---|---|---|---|---|---|")
base_mean = base_ppl = None
for name in ("base", "sft", "dpo"):
    h = load(f"results/{name}_humanevalx.json") or {}
    p = load(f"results/{name}_perplexity.json") or {}
    vals = [h.get(l, {}).get("pass@1") for l in ("cpp", "java", "js")]
    mean = sum(vals) / 3 if all(v is not None for v in vals) else None
    ce = [h.get(l, {}).get("compile_error_rate") for l in ("cpp", "java", "js")]
    ce_mean = sum(ce) / 3 if all(v is not None for v in ce) else None
    ppl = p.get("ppl")
    if name == "base":
        base_mean, base_ppl = mean, ppl
    out(f"| {name} | " + " | ".join(pct(v) for v in vals) + f" | {pct(h.get('python', {}).get('pass@1'))} | "
        f"{pct(mean)} | {pct(ce_mean)} | {num(ppl)} |")
    if name != "base" and mean is not None and base_mean:
        out(f"|  ↳ vs base | | | | | relative {100 * (mean / base_mean - 1):+.1f}%, absolute {100 * (mean - base_mean):+.1f} pts | | "
            f"{'-' if not (ppl and base_ppl) else f'{100 * (1 - ppl / base_ppl):.1f}% lower'} |")

out("\n## Training memory (same batch / seq len)\n")
out("| Setup | Peak allocated | Peak reserved | GPU |")
out("|---|---|---|---|")
v = {}
for name, label in (("vram_lora16", "LoRA, fp16 base"), ("vram_qlora", "QLoRA, NF4 base")):
    s = load(f"runs/{name}/train_stats.json") or {}
    v[name] = s.get("peak_vram_allocated_gb")
    out(f"| {label} | {num(s.get('peak_vram_allocated_gb'), '{:.2f} GB')} | "
        f"{num(s.get('peak_vram_reserved_gb'), '{:.2f} GB')} | {s.get('gpu', '-')} |")
if v.get("vram_lora16") and v.get("vram_qlora"):
    out(f"\nReduction: {100 * (1 - v['vram_qlora'] / v['vram_lora16']):.1f}%")

out("\n## RAG (fixed-size -> AST)\n")
out("| Repo | files | queries | fitting fns split | chunk ends inside fn | recall@5 (whole fn) | hallucinated calls (none / fixed / AST) |")
out("|---|---|---|---|---|---|---|")
for repo in ("gson", "leveldb", "axios"):
    r = load(f"results/rag_{repo}.json")
    if not r:
        continue
    f, t, g = r["fragmentation"], r.get("retrieval", {}), r.get("generation", {})
    hall = " / ".join(num(g.get(c, {}).get("hallucinated_call_rate_pct"), "{:.1f}%") for c in ("none", "fixed", "ast"))
    out(f"| {repo} | {r['files']} | {r.get('queries', '-')} | "
        f"{num(f['fixed']['fitting_functions_split_pct'], '{:.1f}%')} -> {num(f['ast']['fitting_functions_split_pct'], '{:.1f}%')} | "
        f"{num(f['fixed']['chunk_ends_inside_function_pct'], '{:.1f}%')} -> {num(f['ast']['chunk_ends_inside_function_pct'], '{:.1f}%')} | "
        f"{num(t.get('fixed', {}).get('recall@5_whole_function'), '{:.3f}')} -> {num(t.get('ast', {}).get('recall@5_whole_function'), '{:.3f}')} | "
        f"{hall} |")

s = load("data/sft/stats.json")
if s:
    out(f"\nSFT decontamination removed {s.get('total/contaminated', '-')} examples overlapping HumanEval/HumanEval-X.")
p = load("data/pairs/stats.json")
if p:
    out(f"DPO preference pairs: {p.get('pairs', '-')}.")

text = "\n".join(lines)
print(text)
os.makedirs("results", exist_ok=True)
with open("results/SUMMARY.md", "w", encoding="utf-8") as f:
    f.write(text + "\n")
