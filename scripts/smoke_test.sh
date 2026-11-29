#!/usr/bin/env bash
# CPU smoke test of every GPU stage with a tiny random Phi model: catches API / wiring
# errors before spending GPU hours. Numbers it prints are meaningless.
#   PY=.venv-train/Scripts/python bash scripts/smoke_test.sh     (Windows)
#   PY=python bash scripts/smoke_test.sh                          (Kaggle/Linux)
set -euo pipefail
PY=${PY:-python}
TINY=hf-internal-testing/tiny-random-PhiForCausalLM
W=${SMOKE_DIR:-runs/smoke}
rm -rf "$W" && mkdir -p "$W"
export WANDB_MODE=disabled

echo "== tiny SFT data"
$PY - "$W" <<'EOF'
import sys
from datasets import load_from_disk, DatasetDict
ds = load_from_disk("data/sft")
DatasetDict(train=ds["train"].select(range(16)), test=ds["test"].select(range(4))).save_to_disk(sys.argv[1] + "/sft_data")
EOF

echo "== SFT (2 steps)"
$PY -m phi2code.train_sft --model $TINY --data "$W/sft_data" --out "$W/sft" --max-steps 2 --bs 2 --grad-accum 1 --report-to none --optim adamw_torch
echo "== merge"
$PY -m phi2code.merge_adapter --model $TINY --adapter "$W/sft/final" --out "$W/sft_merged"
echo "== pair generation (2 problems/lang, 2 samples)"
$PY -m phi2code.gen_pairs --model $TINY --adapter "$W/sft/final" --limit 2 --n 2 --max-new-tokens 16 --out "$W/pairs"

echo "== DPO on hand-made pairs (random model never passes tests)"
$PY - "$W" <<'EOF'
import sys
from datasets import Dataset, DatasetDict
p = {"prompt": "Instruct: add\nOutput:\nint add(int a, int b) {\n", "chosen": "    return a + b;\n}\n", "rejected": "    return a - b\n}\n"}
DatasetDict(train=Dataset.from_list([p] * 8), test=Dataset.from_list([p] * 2)).save_to_disk(sys.argv[1] + "/dpo_data")
EOF
$PY -m phi2code.train_dpo --model "$W/sft_merged" --data "$W/dpo_data" --out "$W/dpo" --max-steps 2 --bs 2 --grad-accum 1 --report-to none --optim adamw_torch

echo "== eval (2 problems x 4 langs) + perplexity"
$PY -m phi2code.eval_humanevalx --name smoke --model "$W/sft_merged" --adapter "$W/dpo/final" --limit 2 --max-new-tokens 16 --out "$W/results"
$PY -m phi2code.perplexity --name smoke --model "$W/sft_merged" --adapter "$W/dpo/final" --data "$W/sft_data" --limit 4 --out "$W/results"
echo "SMOKE TEST OK"
