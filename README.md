# Phi-2 for C++, Java & JavaScript Code Generation

**SFT · QLoRA (4-bit NF4) · execution-feedback DPO · AST-aware RAG (Tree-sitter + ChromaDB)**

Microsoft's Phi-2 (2.7B), fine-tuned for C++/Java/JavaScript code generation and evaluated by
**executing** generated code on HumanEval-X (C++/Java/JS) and HumanEval (Python).
Stack: PyTorch, Hugging Face Transformers, PEFT, TRL, bitsandbytes, ChromaDB, Tree-sitter.

> **Status.** The full pipeline is implemented, unit-tested (19 tests) and smoke-tested end
> to end. The evaluation harness, the data pipeline and the RAG stage are validated with
> measured results below. The GPU training runs (SFT/DPO metrics, VRAM) are reproducible with
> one notebook ([`colab/phi2_colab.ipynb`](colab/phi2_colab.ipynb)). Their tables fill in from
> the result files and are marked *pending* until then. No number in this README is estimated
> unless it says "computed".

```mermaid
flowchart LR
    A[Phi-2 2.7B] -->|"QLoRA SFT<br/>C++/Java/JS, decontaminated"| B[SFT adapter]
    B -->|merge| C[SFT model]
    C -->|"sample 8× per MBPP problem<br/>compile + run tests"| D[chosen / rejected pairs]
    C -->|"QLoRA DPO, β = 0.1"| E[final model]
    D --> E
    E --> F["Eval: pass@1 on HumanEval-X + HumanEval<br/>in-domain perplexity · peak VRAM"]
    G[code repository] -->|"Tree-sitter: whole functions/classes"| H[(ChromaDB)]
    H -->|top-k context| E
```

---

## 1. Supervised fine-tuning for C++, Java & JavaScript

Phi-2 is trained on instruction → code pairs in the three HumanEval-X languages, using Phi-2's
native `Instruct: … Output:` format and **completion-only loss** (only the code is learned).

**Data** ([`phi2code/prepare_sft_data.py`](phi2code/prepare_sft_data.py), counts in [`results/sft_data_stats.json`](results/sft_data_stats.json)):

| | C++ | Java | JavaScript |
|---|---|---|---|
| Magicoder-OSS-Instruct-75K | 4,386 | 4,371 | – (has none) |
| CodeFeedback-Filtered-Instruction | 1,614 | 1,629 | 6,000 |
| **Total (6k cap per language)** | **6,000** | **6,000** | **6,000** |

* **Benchmark decontamination: 976 examples removed.** HumanEval-X/HumanEval are used *only*
  for evaluation. Training examples are dropped if they share a 13-word n-gram with any benchmark
  prompt/solution, or a distinctive benchmark function name. n-grams shared by 2+ benchmark
  problems are boilerplate (`#include … using namespace std`) and are ignored; a first version
  that counted them flagged 23% of all C++ data ([`phi2code/decontam.py`](phi2code/decontam.py)).
* Exact-duplicate instructions are removed; answers without a code block are dropped; examples
  longer than 1,024 tokens are dropped; 5% is held out for perplexity.

**LoRA:** r = 16, α = 32, dropout 0.05, on all six linear layers
(`q_proj, k_proj, v_proj, dense, fc1, fc2`) → **23,592,960 trainable parameters (0.85%)**,
computed as r·(d_in + d_out) per layer × 32 layers. `train_sft.py` asserts this exact count.

| SFT hyperparameter | Value | Why |
|---|---|---|
| learning rate | 2e-4, cosine, 3% warmup | standard for QLoRA; B = 0 init makes high LR safe |
| effective batch | 4 × 4 grad-accum = 16 | fits a 16 GB T4 |
| max length | 1,024 tokens | covers almost all examples |
| max grad norm | 0.3 | QLoRA paper |
| optimizer | paged AdamW 8-bit | avoids OOM spikes |
| epochs | 1 | more epochs memorise |

## 2. QLoRA + 4-bit NF4, and DPO for syntactic correctness & reliability

**Quantization** ([`phi2code/common.py`](phi2code/common.py)): NF4 weights, double quantization,
16-bit compute (fp16 on T4, bf16 on Ampere+, auto-detected), `prepare_model_for_kbit_training`,
gradient checkpointing.

| Training memory | Value |
|---|---|
| Base weights, fp16 (computed) | 5.56 GB |
| Base weights, NF4 + double quant (computed) | ≈ 1.82 GB |
| **Peak allocated, LoRA on fp16 base, 50 steps** (measured, same batch/seq len) | *pending* |
| **Peak allocated, QLoRA on NF4 base, 50 steps** (measured) | *pending* |

Measured with `torch.cuda.max_memory_allocated()` by two identical 50-step runs
(`train_sft.py --no-quant` vs default). Results go to `runs/vram_*/train_stats.json`.

**Execution-feedback DPO** ([`phi2code/gen_pairs.py`](phi2code/gen_pairs.py), [`phi2code/train_dpo.py`](phi2code/train_dpo.py)):

1. For every MBPP problem translated to C++/Java/JS by MultiPL-E (1,130 problems, never HumanEval),
   sample 8 completions from the SFT model at T = 0.8.
2. **Compile and run** each against the problem's tests in a sandbox (`g++ -std=c++17`, `javac` +
   `java -ea`, `node`), with timeouts and resource limits.
3. *chosen* = passes the tests; *rejected* = fails, with **compile errors preferred**. This
   directly targets syntactic correctness. Problems need ≥ 1 pass and ≥ 1 fail.
4. DPO with β = 0.1, LR 5e-6 (cosine, 10% warmup), on a fresh LoRA.

The DPO reference model must be the *SFT* model. With PEFT, TRL's reference is "the policy
with adapters disabled", which would be raw Phi-2. So the SFT adapter is first merged into
fp16 Phi-2, then DPO trains a new adapter on top: one copy of the weights in memory, and the
correct reference.

## 3. AST-aware RAG with ChromaDB + Tree-sitter

[`phi2code/rag/`](phi2code/rag/). The Tree-sitter chunker keeps every function, method and class
whole. A class too big for the budget is split at its child definitions, and each piece
carries the class header as context. Code between definitions (imports, globals) is grouped
separately, and tiny neighbouring chunks are merged. The baseline is fixed-size line windows
with the **same 1,500-character budget**. Embeddings: `bge-small-en-v1.5`; store: ChromaDB (cosine).

**Measured on three pinned open-source repositories** (library sources only, tests excluded;
[`scripts/fetch_rag_repos.sh`](scripts/fetch_rag_repos.sh); raw output in `results/rag_*.json`):

| Repository | Functions split although they fit in one chunk | Chunks ending mid-function | Recall@5 (whole function retrieved) |
|---|---|---|---|
| google/gson, Java (83 files, 382 queries) | 16.4% → **0.0%** | 36.3% → **8.2%** | 0.390 → **0.552** |
| google/leveldb, C++ (96 files, 53 queries) | 18.2% → **0.2%** | 39.4% → **8.2%** | 0.321 → **0.623** |
| axios, JavaScript (61 files, 58 queries) | 13.4% → **0.0%** | 19.8% → **5.3%** | 0.638 → **0.793** |

fixed-size → AST. The remaining AST "mid-function" ends come only from functions longer than
the budget.

* **Queries** are each function's doc comment. That comment is **blanked from the indexed code**,
  so retrieval can't just match the comment text.
* **Coverage isn't the explanation:** AST makes ~2× more, smaller chunks, so its top-5 covers
  *less* code than fixed-size, yet recall is higher.
* **See it on real code:** [`docs/rag_example.md`](docs/rag_example.md) shows one gson method
  cut between the `read(...)` signature and its body by fixed-size chunking, and kept whole by AST.
* **Hallucinations:** `eval_rag.py --generate` has the model implement held-out repository
  functions with no context / fixed-size context / AST context. It counts called identifiers
  that exist nowhere in the repository and aren't standard-library names. Flagged names are
  saved for audit. **Hallucinated-call rate: *pending* (GPU run).**
* RAG targets repository-level work. It doesn't change HumanEval pass@1, because those problems
  are self-contained.

## 4. Execution-based evaluation on HumanEval / HumanEval-X

[`phi2code/eval_humanevalx.py`](phi2code/eval_humanevalx.py): all 164 problems per language,
greedy pass@1, unbiased pass@k estimator for n > 1. Base, SFT and SFT+DPO use identical prompts
and settings. Generated code is cut at the end of the function by a brace-aware lexer that
skips strings, comments and JS template literals. Python uses the HumanEval stop sequences.

**Harness validation** ([`scripts/validate_harness.py`](scripts/validate_harness.py), [`results/harness_validation.json`](results/harness_validation.json)). Before trusting
any model score, every benchmark's reference solutions are run through the harness:

| | C++ | Java | JavaScript | Python |
|---|---|---|---|---|
| Canonical solutions pass | **164/164** ² | **164/164** | **163/164** ³ | **164/164** |
| Empty function body passes | 1/164 ¹ | 0/164 | 0/164 | 0/164 |

¹ CPP/23's test calls libc `strlen` instead of the candidate: a known dataset bug, so any body passes.
² On Colab (Ubuntu, g++ 13, boost + OpenSSL installed by the setup script). The committed JSON comes
from a Windows machine without those libraries: 161/164, the 3 misses are `boost/any.hpp` and `openssl/md5.h`.
³ JavaScript/162 needs the `js-md5` npm package, which the setup script installs; not yet re-validated with it.

**Bug this caught:** HumanEval-X's JavaScript tests use `console.assert`, which only *logs* in
Node and never fails. Without a fix, **every JavaScript program scores as correct, even an
empty function.** The harness now makes asserts throw, and also calls three JS test functions
the dataset defines but never invokes (JavaScript/32, /119, /151).

**Model results** (`results/*_humanevalx.json`, `results/*_perplexity.json`; table regenerated by
[`scripts/summarize_results.py`](scripts/summarize_results.py)):

| Model | C++ | Java | JS | Python (not trained) | Compile errors (C++/Java/JS) | In-domain perplexity |
|---|---|---|---|---|---|---|
| Phi-2 base | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| + SFT | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| + SFT + DPO | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

Perplexity is measured on held-out SFT completions (code tokens only), so part of any drop is
format learning ("in-domain"). Pass@1 is the primary metric.

---

## Fixes to the upstream pipeline

Started from [eyess-glitch/phi-2-fine-tuning](https://github.com/eyess-glitch/phi-2-fine-tuning):

* **SFT read a column that didn't exist** (`instruction` on a `text`-only dataset): real columns are now mapped and the schema printed.
* **DPO** had no `peft_config`, so it wasn't QLoRA and loaded two models. Its default dataset had no `chosen`/`rejected` columns. Its LR was 2e-4 constant.
* **bf16 was hard-coded**, which breaks on T4 GPUs; the dtype is now auto-detected.
* **TRL API drift:** `max_seq_length` → `max_length`, `tokenizer` → `processing_class`, removed completion collator → `completion_only_loss`.
* **No pinned versions:** all versions are now pinned in [`requirements.txt`](requirements.txt).

## Repository layout

```
phi2code/
  common.py             prompts, NF4/LoRA config, model loading
  prepare_sft_data.py   SFT data: sources, filtering, balancing
  decontam.py           benchmark n-gram / name filter
  train_sft.py          QLoRA SFT (+ VRAM measurement)
  gen_pairs.py          execution-feedback preference pairs
  merge_adapter.py      SFT adapter -> fp16 base (DPO reference)
  train_dpo.py          QLoRA DPO
  sandbox.py            compile/run judge for C++/Java/JS/Python
  postprocess.py        function-boundary truncation
  programs.py           prompt + completion + tests assembly
  eval_humanevalx.py    pass@k on HumanEval-X / HumanEval
  perplexity.py         in-domain perplexity
  rag/                  Tree-sitter chunkers, ChromaDB store, RAG metrics + eval
colab/phi2_colab.ipynb  full pipeline, resumable, results saved to Google Drive
kaggle/                 same pipeline as two 12 h Kaggle sessions
scripts/                harness validation, smoke test, RAG repo fetch, result summaries
tests/                  19 tests: judge, truncation, pass@k, chunkers, RAG metrics
results/                measured outputs (JSON) backing every number above
docs/rag_example.md     fixed-size vs AST chunking on a real method
```

## Reproduce

* **Everything (GPU):** open [`colab/phi2_colab.ipynb`](colab/phi2_colab.ipynb) in Colab, choose a T4 GPU, then *Run all*.
  It resumes after disconnects: finished steps are skipped, training resumes from checkpoints.
* **CPU-only parts:**

```bash
pip install -r requirements.txt
python -m pytest tests -q                       # needs g++, javac/java, node
python scripts/validate_harness.py              # harness validation table
bash scripts/fetch_rag_repos.sh
python -m phi2code.rag.eval_rag --repo rag_repos/gson/gson/src/main/java --name gson
bash scripts/smoke_test.sh                      # every GPU stage on CPU with a tiny model
```

## References

Phi-2 (Microsoft, 2023) · LoRA (Hu et al., 2021) · QLoRA / NF4 (Dettmers et al., 2023) ·
DPO (Rafailov et al., 2023) · HumanEval & pass@k (Chen et al., 2021) · HumanEval-X (CodeGeeX, Zheng et al., 2023) ·
MultiPL-E (Cassano et al., 2022) · Magicoder (Wei et al., 2023) · OpenCodeInterpreter / CodeFeedback (Zheng et al., 2024) ·
RAG (Lewis et al., 2020) · Tree-sitter · ChromaDB.
