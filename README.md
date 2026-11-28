# Phi-2 for C++/Java/JS Code Generation & Debugging

QLoRA SFT → execution-feedback DPO → AST-aware RAG on **Phi-2 (2.78B)**, evaluated on all
164 HumanEval-X problems per language. Built from (and fixing) the open-source
[phi-2-fine-tuning](https://github.com/eyess-glitch/phi-2-fine-tuning) pipeline.

```
Phi-2 ─SFT (QLoRA, Magicoder C++/Java/JS, decontaminated)─► SFT adapter ─merge─► SFT model
   SFT model ─sample 8 × MBPP (MultiPL-E) → compile + run─► chosen/rejected pairs
   SFT model ─DPO (QLoRA, β=0.1)─► final adapter
   Eval: HumanEval-X pass@1 (C++/Java/JS) · in-domain perplexity · peak VRAM (LoRA-fp16 vs QLoRA)
   Inference: Tree-sitter chunks → ChromaDB → top-k context   (stage 4, recall@5 vs fixed-size)
```

## Results

Filled only from files in `results/` and `runs/*/train_stats.json`. Nothing here is estimated.

| Model | C++ pass@1 | Java pass@1 | JS pass@1 | C++ compile-err | In-domain PPL |
|---|---|---|---|---|---|
| Phi-2 base | – | – | – | – | – |
| + SFT | – | – | – | – | – |
| + SFT + DPO | – | – | – | – | – |

| Training memory (same bs/seq len, 50 steps) | Peak allocated |
|---|---|
| LoRA, fp16 base | – |
| QLoRA, NF4 base | – |

## Run order (Kaggle T4 / L4)

```bash
bash scripts/setup_kaggle.sh
python -m phi2code.prepare_sft_data --out data/sft
python -m phi2code.train_sft --data data/sft --out runs/vram_lora16 --max-steps 50 --report-to none --no-quant
python -m phi2code.train_sft --data data/sft --out runs/vram_qlora  --max-steps 50 --report-to none
python -m phi2code.train_sft --data data/sft --out runs/sft
python -m phi2code.merge_adapter --adapter runs/sft/final --out runs/sft_merged
python -m phi2code.gen_pairs --adapter runs/sft/final --out data/pairs
python -m phi2code.train_dpo --model runs/sft_merged --data data/pairs/dpo --out runs/dpo
for m in base sft dpo; do ...; done   # see eval_humanevalx.py / perplexity.py docstrings
```

## Design notes

* **No benchmark leakage.** HumanEval-X is eval-only. SFT data is filtered against it
  (10-gram + function-name match, counts in `data/sft/stats.json`); DPO pairs come from
  MBPP via MultiPL-E.
* **LoRA r=16, α=32 on `q_proj,k_proj,v_proj,dense,fc1,fc2`** → 23,592,960 trainable params
  (0.85%). `train_sft.py` asserts this count.
* **DPO reference = SFT model.** SFT adapter is merged into fp16 Phi-2 first, then DPO adds a
  fresh LoRA, so "adapters disabled" is the SFT model, not raw Phi-2. One weight copy in memory.
* **Judge.** `phi2code/sandbox.py` compiles/runs with timeouts (`g++ -std=c++17`, `javac` +
  `java -ea`, `node --check` + `node`). `tests/` checks it against pass/fail/compile-error cases.
* **Harness validated** (`scripts/validate_harness.py`): canonical solutions pass 164/164 Java,
  163/164 JS and 161/164 C++ on a machine without boost/OpenSSL/js-md5; those 4 failures are
  missing libraries, which `setup_kaggle.sh` installs. Empty bodies pass 0/164 (JS, Java) and
  1/164 (C++: CPP/23's test calls libc `strlen`, a known dataset bug). Bugs this caught:
  HumanEval-X JS tests use `console.assert`, which never fails in Node, so every JS program
  "passed". Asserts now throw, and three JS tests that were never invoked are now called.
* **T4 has no bf16** → dtype is auto-detected (upstream hard-coded bf16).
