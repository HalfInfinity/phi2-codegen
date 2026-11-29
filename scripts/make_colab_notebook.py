"""Generate colab/phi2_colab.ipynb: the whole pipeline, Drive-backed and resumable.

Every step has a "done" marker on Google Drive and is skipped once it exists, SFT/DPO resume
from their last checkpoint and pair generation resumes per language - so after a Colab
disconnect you just reconnect and Run all again.

    python scripts/make_colab_notebook.py
"""
import json
import os

CELLS = [
    ("markdown", """# Phi-2 code-gen pipeline on Colab (resumable)
1. **Runtime -> Change runtime type -> T4 GPU.**
2. **Runtime -> Run all.** Approve the Google Drive pop-up (everything is saved to `MyDrive/phi2-codegen`).
3. Keep this tab open. If Colab disconnects or you hit the GPU limit, reconnect later and **Run all** again:
   finished steps are skipped, training resumes from its last checkpoint.

Total GPU time is roughly 11-15 h, split over as many sessions as Colab gives you."""),
    ("code", r'''import os, subprocess, json, time
from google.colab import drive
drive.mount("/content/drive")

REPO_URL = "https://github.com/HalfInfinity/phi2-codegen.git"
WORK = "/content/phi2"                                  # code (fresh clone every session)
DRIVE = "/content/drive/MyDrive/phi2-codegen"           # results, data, checkpoints (persistent)
MERGED = "/content/sft_merged"                          # 5.6 GB merged model: local, rebuilt when needed
os.environ["WANDB_MODE"] = "disabled"

def run(cmd, env=None):
    print(f"\n$ {cmd}", flush=True); t = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env={**os.environ, **(env or {})})
    for line in p.stdout: print(line, end="", flush=True)
    if p.wait() != 0: raise RuntimeError(f"failed ({p.returncode}): {cmd}")
    print(f"[{(time.time() - t) / 60:.1f} min]", flush=True)

def done(*paths):
    return all(os.path.exists(os.path.join(WORK, p) if not p.startswith("/") else p) for p in paths)

def step(title, markers, *cmds):
    if done(*markers):
        print(f"SKIP (already done): {title}"); return
    print(f"\n==================== {title} ====================")
    for c in cmds: run(c)
'''),
    ("code", r'''# --- code + persistent folders
if not os.path.isdir(WORK):
    subprocess.run(f"git clone -q {REPO_URL} {WORK}", shell=True, check=True)
else:
    run("git pull -q")
run("git log --oneline -1")
for d in ("runs", "data", "results"):
    os.makedirs(f"{DRIVE}/{d}", exist_ok=True)
    if os.path.islink(f"{WORK}/{d}"):
        continue                       # already linked (re-run in the same session)
    if os.path.isdir(f"{WORK}/{d}"):
        if d == "results":             # keep the committed results (harness validation, RAG CPU numbers)
            run(f"cp -rn results/. {DRIVE}/results/")
        run(f"rm -rf {d}")
    os.symlink(f"{DRIVE}/{d}", f"{WORK}/{d}")

# --- libraries + compilers (validation only in the first session)
first = not os.path.exists(f"{DRIVE}/results/.setup_validated")
run("bash scripts/setup_kaggle.sh", env=None if first else {"SKIP_VALIDATE": "1"})
open(f"{DRIVE}/results/.setup_validated", "w").close()
'''),
    ("markdown", "## Stage 1: data, VRAM comparison, SFT, base/SFT evaluation"),
    ("code", r'''step("SFT data (Magicoder + CodeFeedback, decontaminated)", ["data/sft/stats.json"],
     "rm -rf data/sft", "python -m phi2code.prepare_sft_data --out data/sft")

step("VRAM: LoRA on fp16 base, 50 steps", ["runs/vram_lora16/train_stats.json"],
     "rm -rf runs/vram_lora16",
     "python -m phi2code.train_sft --data data/sft --out runs/vram_lora16 --max-steps 50 --report-to none --no-quant")
step("VRAM: QLoRA on NF4 base, 50 steps", ["runs/vram_qlora/train_stats.json"],
     "rm -rf runs/vram_qlora",
     "python -m phi2code.train_sft --data data/sft --out runs/vram_qlora --max-steps 50 --report-to none")
run("cat runs/vram_lora16/train_stats.json runs/vram_qlora/train_stats.json")
'''),
    ("code", r'''step("SFT, 1 epoch (resumes from checkpoints)", ["runs/sft/final/adapter_config.json"],
     "python -m phi2code.train_sft --data data/sft --out runs/sft --report-to none")
'''),
    ("code", r'''step("Eval base", ["results/base_humanevalx.json"], "python -m phi2code.eval_humanevalx --name base")
step("Eval SFT", ["results/sft_humanevalx.json"], "python -m phi2code.eval_humanevalx --name sft --adapter runs/sft/final")
step("Perplexity base", ["results/base_perplexity.json"], "python -m phi2code.perplexity --name base")
step("Perplexity SFT", ["results/sft_perplexity.json"], "python -m phi2code.perplexity --name sft --adapter runs/sft/final")
run("python scripts/summarize_results.py")
'''),
    ("markdown", "## Stage 2: preference pairs, DPO, final evaluation, RAG hallucination test"),
    ("code", r'''step("Preference pairs: 8 samples x MBPP per language, compile + run (resumes per language)",
     ["data/pairs/dpo/dataset_dict.json"],
     "python -m phi2code.gen_pairs --adapter runs/sft/final --out data/pairs")
run("cat data/pairs/stats.json")
'''),
    ("code", r'''def rag_done(repo):
    try: return "generation" in json.load(open(f"{WORK}/results/rag_{repo}.json"))
    except Exception: return False

need_merged = not (done("runs/dpo/final/adapter_config.json", "results/dpo_humanevalx.json",
                        "results/dpo_perplexity.json") and all(rag_done(r) for r in ("gson", "leveldb", "axios")))
if need_merged:
    step("Merge SFT adapter into fp16 Phi-2 (DPO reference = SFT model)", [f"{MERGED}/config.json"],
         f"python -m phi2code.merge_adapter --adapter runs/sft/final --out {MERGED}")
'''),
    ("code", r'''step("DPO (resumes from checkpoints). Watch rewards/accuracies -> 0.7-0.9; logps/chosen must not collapse",
     ["runs/dpo/final/adapter_config.json"],
     f"python -m phi2code.train_dpo --model {MERGED} --data data/pairs/dpo --out runs/dpo --report-to none")
step("Eval SFT+DPO", ["results/dpo_humanevalx.json"],
     f"python -m phi2code.eval_humanevalx --name dpo --model {MERGED} --adapter runs/dpo/final")
step("Perplexity SFT+DPO", ["results/dpo_perplexity.json"],
     f"python -m phi2code.perplexity --name dpo --model {MERGED} --adapter runs/dpo/final")
'''),
    ("code", r'''run("bash scripts/fetch_rag_repos.sh")
common = f"--generate --model {MERGED} --adapter runs/dpo/final --n-targets 60"
repos = {
    "gson": "rag_repos/gson/gson/src/main/java",
    "leveldb": "rag_repos/leveldb --exclude '*_test.cc' 'benchmarks/*' 'third_party/*' 'issues/*' 'util/testutil.*'",
    "axios": "rag_repos/axios/lib",
}
for name, path in repos.items():
    if rag_done(name):
        print("SKIP (already done): RAG", name); continue
    run(f"python -m phi2code.rag.eval_rag --repo {path} --name {name} {common}")
'''),
    ("code", r'''run("python scripts/summarize_results.py")
run("rm -rf runs/sft/checkpoint-* runs/dpo/checkpoint-*")   # free Drive space once everything is done
print("ALL DONE - results are in MyDrive/phi2-codegen/results (SUMMARY.md has every table)")
'''),
]


def main():
    cells = []
    for kind, src in CELLS:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}}}
    os.makedirs("colab", exist_ok=True)
    with open("colab/phi2_colab.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote colab/phi2_colab.ipynb")


if __name__ == "__main__":
    main()
