"""Generate the two Kaggle notebooks (each fits in one 12 h GPU session).

    python scripts/make_kaggle_notebooks.py   ->  kaggle/stage1_sft.ipynb, kaggle/stage2_dpo_rag.ipynb
"""
import json
import os

HELPER = r'''import os, subprocess, sys, time
def run(cmd, cwd=None):
    """Run a shell command, stream its output, stop the notebook if it fails."""
    print(f"\n$ {cmd}", flush=True); t = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd or WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end="", flush=True)
    if p.wait() != 0: raise RuntimeError(f"failed ({p.returncode}): {cmd}")
    print(f"[{(time.time() - t) / 60:.1f} min]", flush=True)
'''

CONFIG = r'''# ======== EDIT THIS ========
REPO_URL = "https://github.com/<your-username>/<your-repo>.git"
# ===========================
WORK = "/kaggle/working/phi2"
os.environ["WANDB_MODE"] = "disabled"   # set to "online" + add a WANDB_API_KEY secret if you want W&B charts
'''

SETUP = r'''if not os.path.isdir(WORK):
    subprocess.run(f"git clone -q {REPO_URL} {WORK}", shell=True, check=True)
run("git log --oneline -1")
run("bash scripts/setup_kaggle.sh")          # installs pinned libs + JDK/Node/boost, runs tests + harness validation
run("python -c \"import torch, transformers, trl, peft, bitsandbytes as b; print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__, b.__version__, torch.cuda.get_device_name(0))\"")
'''


def nb(cells):
    out = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


STAGE1 = nb([
    ("markdown", """# Stage 1 - SFT (QLoRA) + VRAM comparison + base/SFT evaluation
Settings: **Accelerator = GPU T4 x2** (one is used), **Internet = On**. Edit `REPO_URL`, then
**Save Version -> Save & Run All (Commit)** so it runs in the background (~6-8 h).
Outputs kept in `/kaggle/working/phi2/{runs,results,data}`: add this notebook's output as an input to Stage 2."""),
    ("code", HELPER + CONFIG),
    ("code", SETUP),
    ("markdown", "## 1. Training data (Magicoder + CodeFeedback, C++/Java/JS, decontaminated)"),
    ("code", 'run("python -m phi2code.prepare_sft_data --out data/sft")\nrun("cat data/sft/stats.json")'),
    ("markdown", "## 2. VRAM: LoRA on fp16 base vs QLoRA on NF4 base (same batch / sequence length, 50 steps)"),
    ("code", 'run("python -m phi2code.train_sft --data data/sft --out runs/vram_lora16 --max-steps 50 --report-to none --no-quant")\n'
             'run("python -m phi2code.train_sft --data data/sft --out runs/vram_qlora --max-steps 50 --report-to none")\n'
             'run("cat runs/vram_lora16/train_stats.json runs/vram_qlora/train_stats.json")'),
    ("markdown", "## 3. Full SFT (1 epoch)"),
    ("code", 'run("python -m phi2code.train_sft --data data/sft --out runs/sft --report-to none")\nrun("cat runs/sft/train_stats.json")'),
    ("markdown", "## 4. Evaluate base and SFT: pass@1 (HumanEval-X C++/Java/JS + HumanEval Python), perplexity"),
    ("code", 'run("python -m phi2code.eval_humanevalx --name base")\n'
             'run("python -m phi2code.eval_humanevalx --name sft --adapter runs/sft/final")\n'
             'run("python -m phi2code.perplexity --name base")\n'
             'run("python -m phi2code.perplexity --name sft --adapter runs/sft/final")'),
    ("code", 'run("rm -rf runs/vram_*/checkpoint-* runs/sft/checkpoint-*")  # keep outputs small\n'
             'run("python scripts/summarize_results.py")'),
])

STAGE2 = nb([
    ("markdown", """# Stage 2 - execution-feedback DPO + final evaluation + RAG hallucination test
Settings: **GPU T4**, **Internet = On**. **Add input -> Your Work -> Stage 1 notebook** (its output).
Edit `REPO_URL` and `STAGE1` below, then **Save & Run All (Commit)** (~5-7 h)."""),
    ("code", HELPER + CONFIG + '\n# folder of Stage 1 output under /kaggle/input (check the right-hand "Input" panel)\n'
             'STAGE1 = "/kaggle/input/stage1-sft/phi2"\n'),
    ("code", SETUP + 'run(f"cp -r {STAGE1}/runs {STAGE1}/results {STAGE1}/data .")\nrun("ls runs results data")\n'),
    ("markdown", "## 1. Merge SFT adapter (so DPO's reference model = SFT model)"),
    ("code", 'run("python -m phi2code.merge_adapter --adapter runs/sft/final --out runs/sft_merged")'),
    ("markdown", "## 2. Preference pairs: sample 8 x MBPP (MultiPL-E) per language, compile + run"),
    ("code", 'run("python -m phi2code.gen_pairs --adapter runs/sft/final --out data/pairs")\nrun("cat data/pairs/stats.json")'),
    ("markdown", "## 3. DPO (QLoRA, beta=0.1). Watch `rewards/accuracies` (-> 0.7-0.9) and `logps/chosen` (should not collapse)."),
    ("code", 'run("python -m phi2code.train_dpo --model runs/sft_merged --data data/pairs/dpo --out runs/dpo --report-to none")\nrun("cat runs/dpo/train_stats.json")'),
    ("markdown", "## 4. Final evaluation"),
    ("code", 'run("python -m phi2code.eval_humanevalx --name dpo --model runs/sft_merged --adapter runs/dpo/final")\n'
             'run("python -m phi2code.perplexity --name dpo --model runs/sft_merged --adapter runs/dpo/final")'),
    ("markdown", "## 5. RAG: fragmentation + recall (CPU) and hallucinated identifiers (GPU) on gson / leveldb / axios"),
    ("code", 'run("bash scripts/fetch_rag_repos.sh")\n'
             'common = "--generate --model runs/sft_merged --adapter runs/dpo/final --n-targets 60"\n'
             'run(f"python -m phi2code.rag.eval_rag --repo rag_repos/gson/gson/src/main/java --name gson {common}")\n'
             'run(f"python -m phi2code.rag.eval_rag --repo rag_repos/leveldb --name leveldb --exclude \'*_test.cc\' \'benchmarks/*\' \'third_party/*\' \'issues/*\' \'util/testutil.*\' {common}")\n'
             'run(f"python -m phi2code.rag.eval_rag --repo rag_repos/axios/lib --name axios {common}")'),
    ("code", 'run("rm -rf runs/sft_merged runs/dpo/checkpoint-* rag_repos")  # merged model is 5.6 GB and reproducible\n'
             'run("python scripts/summarize_results.py")'),
])

if __name__ == "__main__":
    os.makedirs("kaggle", exist_ok=True)
    for name, book in [("stage1_sft", STAGE1), ("stage2_dpo_rag", STAGE2)]:
        with open(f"kaggle/{name}.ipynb", "w", encoding="utf-8") as f:
            json.dump(book, f, indent=1)
        print("wrote", f"kaggle/{name}.ipynb")
