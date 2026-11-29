## Pass@1 (greedy) and perplexity

| Model | C++ | Java | JS | Python | mean C++/Java/JS | compile-err C++/Java/JS | in-domain PPL |
|---|---|---|---|---|---|---|---|
| base | - | - | - | - | - | - | - |
| sft | - | - | - | - | - | - | - |
| dpo | - | - | - | - | - | - | - |

## Training memory (same batch / seq len)

| Setup | Peak allocated | Peak reserved | GPU |
|---|---|---|---|
| LoRA, fp16 base | - | - | - |
| QLoRA, NF4 base | - | - | - |

## RAG (fixed-size -> AST)

| Repo | files | queries | fitting fns split | chunk ends inside fn | recall@5 (whole fn) | hallucinated calls (none / fixed / AST) |
|---|---|---|---|---|---|---|
| gson | 83 | 382 | 16.4% -> 0.0% | 36.3% -> 8.2% | 0.390 -> 0.552 | - / - / - |
| leveldb | 96 | 53 | 18.2% -> 0.2% | 39.4% -> 8.2% | 0.321 -> 0.623 | - / - / - |
| axios | 61 | 58 | 13.4% -> 0.0% | 19.8% -> 5.3% | 0.638 -> 0.793 | - / - / - |

SFT decontamination removed 976 examples overlapping HumanEval/HumanEval-X.
