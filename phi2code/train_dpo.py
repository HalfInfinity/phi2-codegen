"""Stage 3: QLoRA DPO on execution-feedback pairs.

Template: TRL `examples/scripts/dpo.py`. Fixes vs. upstream `dpo_train.py`:
  * upstream passed no `peft_config` (full-model DPO, not QLoRA, two model copies);
  * upstream's default dataset had no `chosen`/`rejected` columns;
  * `tokenizer=` -> `processing_class=`, beta lives in DPOConfig;
  * LR 2e-4 constant -> 5e-6 cosine with warmup.

    python -m phi2code.train_dpo --model runs/sft_merged --data data/pairs/dpo --out runs/dpo
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from phi2code.common import compute_dtype, last_checkpoint, load_model, load_tokenizer, lora_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/sft_merged", help="merged SFT model (= reference)")
    ap.add_argument("--data", default="data/pairs/dpo")
    ap.add_argument("--out", default="runs/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rpo-alpha", type=float, default=None, help="add NLL on chosen if logps/chosen collapses")
    ap.add_argument("--report-to", default="wandb")
    ap.add_argument("--optim", default="paged_adamw_8bit", help="adamw_torch for CPU smoke tests")
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    from datasets import load_from_disk
    from trl import DPOConfig, DPOTrainer

    ds = load_from_disk(args.data)
    keep = ["prompt", "chosen", "rejected"]
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in keep])
    tok = load_tokenizer(args.model)
    model = load_model(args.model, quantize=True, for_training=True)

    bf16 = compute_dtype() == torch.bfloat16
    cfg = DPOConfig(
        output_dir=args.out,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        max_length=1024,
        max_prompt_length=512,
        optim=args.optim,
        fp16=torch.cuda.is_available() and not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        precompute_ref_log_probs=True,  # reference pass once, not every step
        rpo_alpha=args.rpo_alpha,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to=args.report_to,
        seed=42,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # with peft_config: reference = this model with the LoRA disabled
        args=cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=tok,
        peft_config=lora_config(),
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=last_checkpoint(args.out))
    stats = {"peak_vram_allocated_gb": (torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None),
             "steps": trainer.state.global_step, "train_pairs": len(ds["train"]),
             "final_eval": trainer.evaluate()}
    print(json.dumps(stats, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    trainer.save_model(os.path.join(args.out, "final"))


if __name__ == "__main__":
    main()
