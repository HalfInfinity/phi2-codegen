"""Stage 1: QLoRA SFT of Phi-2 on C++/Java/JS instructions.

Template: TRL `examples/scripts/sft.py`. Project changes: TRL>=0.20 API (`max_length`,
prompt/completion columns + `completion_only_loss`), fp16 on T4, LoRA on all linear layers,
trainable-param sanity check, peak-VRAM logging.

    python -m phi2code.train_sft --data data/sft --out runs/sft
    # VRAM comparison (same batch/seq len, 50 steps each):
    python -m phi2code.train_sft --data data/sft --out runs/vram_qlora --max-steps 50 --report-to none
    python -m phi2code.train_sft --data data/sft --out runs/vram_lora16 --max-steps 50 --report-to none --no-quant
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from phi2code.common import (BASE_MODEL, EXPECTED_TRAINABLE_R16, compute_dtype, last_checkpoint, load_model,
                             load_tokenizer, lora_config, trainable_breakdown)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-quant", action="store_true", help="LoRA on fp16 base (VRAM baseline)")
    ap.add_argument("--report-to", default="wandb")
    ap.add_argument("--optim", default="paged_adamw_8bit", help="adamw_torch for CPU smoke tests")
    args = ap.parse_args()

    from datasets import load_from_disk
    from peft import get_peft_model
    from trl import SFTConfig, SFTTrainer

    ds = load_from_disk(args.data)
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in ("prompt", "completion")])
    tok = load_tokenizer(args.model)
    model = load_model(args.model, quantize=not args.no_quant, for_training=True)
    if args.no_quant:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    model = get_peft_model(model, lora_config(args.r, args.alpha))
    breakdown = trainable_breakdown(model)
    total = sum(breakdown.values())
    print("trainable by module:", breakdown, "total:", total)
    model.print_trainable_parameters()
    if args.r == 16 and args.model == BASE_MODEL:
        assert total == EXPECTED_TRAINABLE_R16, f"target_modules mismatch: {total} != {EXPECTED_TRAINABLE_R16}"

    bf16 = compute_dtype() == torch.bfloat16
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=0.3,
        weight_decay=0.0,
        optim=args.optim,
        fp16=torch.cuda.is_available() and not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_len,
        completion_only_loss=True,  # loss only on the code after "Output:"
        packing=False,
        logging_steps=10,
        eval_strategy="steps" if args.max_steps < 0 else "no",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        report_to=args.report_to,
        seed=42,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"],
                         eval_dataset=ds["test"], processing_class=tok)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last_checkpoint(args.out))
    stats = {
        "mode": "lora_fp16" if args.no_quant else "qlora_nf4",
        "peak_vram_allocated_gb": (torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None),
        "peak_vram_reserved_gb": (torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else None),
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "batch_size": args.bs, "grad_accum": args.grad_accum, "max_len": args.max_len,
        "steps": trainer.state.global_step, "seconds": time.time() - t0,
        "trainable_params": total,
    }
    print(json.dumps(stats, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    trainer.save_model(os.path.join(args.out, "final"))


if __name__ == "__main__":
    main()
