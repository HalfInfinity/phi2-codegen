# Phi-2 for C++/Java/JS Code Generation

QLoRA SFT → execution-feedback DPO → AST-aware RAG on **Phi-2 (2.78B)**, evaluated with
execution on HumanEval-X (C++/Java/JS) and HumanEval (Python), 164 problems each. Built from
(and fixing) the open-source [phi-2-fine-tuning](https://github.com/eyess-glitch/phi-2-fine-tuning) pipeline.

```
Phi-2 ─SFT (QLoRA, Magicoder C++/Java/JS, decontaminated)─► SFT adapter ─merge─► SFT model
   SFT model ─sample 8 × MBPP (MultiPL-E) → compile + run─► chosen/rejected pairs
   SFT model ─DPO (QLoRA, β=0.1)─► final adapter
   Eval: pass@1 on HumanEval-X + HumanEval · in-domain perplexity · peak VRAM (LoRA-fp16 vs QLoRA)
   RAG: Tree-sitter chunks → ChromaDB → top-k context
        vs fixed-size chunks: fragmentation · recall@k · hallucinated identifiers
```

## Results

Filled only from files in `results/` and `runs/*/train_stats.json`. Nothing here is estimated.

| Model | C++ | Java | JS | Python (not trained) | C++/Java/JS compile-err | In-domain PPL |
|---|---|---|---|---|---|---|
| Phi-2 base | – | – | – | – | – | – |
| + SFT | – | – | – | – | – | – |
| + SFT + DPO | – | – | – | – | – | – |

pass@1, greedy decoding. Python is HumanEval, a regression check on a language we didn't train on.

| Training memory (same bs/seq len, 50 steps) | Peak allocated |
|---|---|
| LoRA, fp16 base | – |
| QLoRA, NF4 base | – |

RAG, fixed-size → AST (Tree-sitter) chunks, same 1500-char budget, `bge-small-en-v1.5`,
library sources only (pinned in `scripts/fetch_rag_repos.sh`). Queries = doc comments, blanked
from the index.

| Repo (files, queries) | Functions that fit but are split | Chunk ends inside a function | Recall@5, whole function | Hallucinated-call rate (no RAG / fixed / AST) |
|---|---|---|---|---|
| gson, Java (83, 382) | 16.4% → **0.0%** | 36.3% → 8.2% | 0.390 → **0.552** | – / – / – |
| leveldb, C++ (96, 53) | 18.2% → **0.2%** | 39.4% → 8.2% | 0.321 → **0.623** | – / – / – |
| axios, JS (61, 58) | 13.4% → **0.0%** | 19.8% → 5.3% | 0.638 → **0.793** | – / – / – |

AST produces ~2× more (smaller) chunks, so its top-5 covers *less* code; the recall gain is
not from coverage. `scripts/summarize_results.py` regenerates all tables from the result files.

## Run order (Kaggle T4 / L4)

**Colab:** `colab/phi2_colab.ipynb` runs everything, saves to Google Drive, and is resumable:
after a disconnect, *Run all* again. Finished steps are skipped, SFT/DPO resume from their
last checkpoint, and pair generation resumes per language. **Kaggle:** `kaggle/stage1_sft.ipynb`
then `kaggle/stage2_dpo_rag.ipynb` (one 12 h session each). Regenerate them with
`scripts/make_colab_notebook.py` / `scripts/make_kaggle_notebooks.py`. `scripts/smoke_test.sh` runs every stage on
CPU with a tiny model first. The underlying commands:

```bash
bash scripts/setup_kaggle.sh
python -m phi2code.prepare_sft_data --out data/sft
python -m phi2code.train_sft --data data/sft --out runs/vram_lora16 --max-steps 50 --report-to none --no-quant
python -m phi2code.train_sft --data data/sft --out runs/vram_qlora  --max-steps 50 --report-to none
python -m phi2code.train_sft --data data/sft --out runs/sft
python -m phi2code.merge_adapter --adapter runs/sft/final --out runs/sft_merged
python -m phi2code.gen_pairs --adapter runs/sft/final --out data/pairs
python -m phi2code.train_dpo --model runs/sft_merged --data data/pairs/dpo --out runs/dpo

python -m phi2code.eval_humanevalx --name base
python -m phi2code.eval_humanevalx --name sft --adapter runs/sft/final
python -m phi2code.eval_humanevalx --name dpo --model runs/sft_merged --adapter runs/dpo/final
python -m phi2code.perplexity --name base
python -m phi2code.perplexity --name sft --adapter runs/sft/final
python -m phi2code.perplexity --name dpo --model runs/sft_merged --adapter runs/dpo/final

# RAG on a real C++/Java/JS repository (CPU part, then the GPU part)
python -m phi2code.rag.eval_rag --repo path/to/repo --name repo
python -m phi2code.rag.eval_rag --repo path/to/repo --name repo --generate \
    --model runs/sft_merged --adapter runs/dpo/final --n-targets 60
```

## Design notes

* **No benchmark leakage.** HumanEval-X/HumanEval are eval-only. SFT data is filtered against
  all four languages (10-gram + function-name match, counts in `data/sft/stats.json`); DPO
  pairs come from MBPP via MultiPL-E.
* **LoRA r=16, α=32 on `q_proj,k_proj,v_proj,dense,fc1,fc2`** → 23,592,960 trainable params
  (0.85%). `train_sft.py` asserts this count.
* **DPO reference = SFT model.** SFT adapter is merged into fp16 Phi-2 first, then DPO adds a
  fresh LoRA, so "adapters disabled" is the SFT model, not raw Phi-2. One weight copy in memory.
* **Judge.** `phi2code/sandbox.py` compiles/runs with timeouts (`g++ -std=c++17`, `javac` +
  `java -ea`, `node --check` + `node`, `py_compile` + `python -I`).
* **Harness validated** (`scripts/validate_harness.py`): canonical solutions pass 164/164 Java,
  164/164 Python, 163/164 JS and 161/164 C++ on a machine without boost/OpenSSL/js-md5; those 4
  failures are missing libraries, which `setup_kaggle.sh` installs. Empty bodies pass 0/164
  (Java, JS, Python) and 1/164 (C++: CPP/23's test calls libc `strlen`, a known dataset bug).
  Bugs this caught: HumanEval-X JS tests use `console.assert`, which never fails in Node, so
  every JS program "passed". Asserts now throw, and three JS tests that were never invoked are now called.
* **AST-aware RAG** (`phi2code/rag/`). Both chunkers get the same character budget.
  * The Tree-sitter chunker keeps functions, methods and classes whole. A container that's too
    big is split at its child definitions, each piece carrying the class/namespace header.
    Only a single function bigger than the budget is split, at statement boundaries, and the
    metrics count that as fragmentation.
  * Retrieval uses `bge-small-en-v1.5` embeddings in ChromaDB (cosine). The target function's
    own span is excluded during evaluation.
  * Recall queries come from doc comments, and those comments are blanked from the indexed
    code so retrieval can't just match the comment text.
  * A hallucinated identifier is a called name that exists nowhere in the repo, isn't a
    standard-library name, and isn't defined in the generation. The allowlists are approximate,
    so flagged names are saved for manual audit. The same rule applies to every condition, so
    the comparison is fair.
  * RAG doesn't change HumanEval pass@1: those problems are self-contained.
* **T4 has no bf16** → dtype is auto-detected (upstream hard-coded bf16).
