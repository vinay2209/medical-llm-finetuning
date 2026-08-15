"""QLoRA fine-tuning of Mistral-7B-Instruct on medical instruction data.

Loads the base model in 4-bit (QLoRA), attaches a LoRA adapter, and trains
with TRL's SFTTrainer, computing loss only on the response span (completion-only
LM) so the model isn't penalized for reproducing the instruction/input tokens.

Usage:
    python src/train.py --config configs/qlora_mistral7b_medical.yaml

Requires a CUDA GPU with bitsandbytes support (see README for hardware notes).
Run `python data/prepare_dataset.py` first to produce data/processed/*.jsonl.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompt_utils import RESPONSE_TEMPLATE, formatting_func, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qlora_mistral7b_medical.yaml")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--push-to-hub-repo", default=None, help="e.g. myuser/mistral7b-medqa-qlora")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    # Heavy deps imported lazily so `--help` and config validation work without a GPU env.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    lora_cfg = config["lora"]
    ds_cfg = config["dataset"]
    train_cfg = config["training"]

    data_dir = Path(args.data_dir)
    train_ds = load_dataset("json", data_files=str(data_dir / "train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=str(data_dir / "val.jsonl"), split="train")
    print(f"train examples: {len(train_ds)} | val examples: {len(val_ds)}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model_id"], trust_remote_code=model_cfg.get("trust_remote_code", False)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # QLoRA (4-bit) requires a CUDA GPU via bitsandbytes. On CPU/MPS-only machines,
    # set quantization.load_in_4bit: false in the config to fall back to plain LoRA
    # (full-precision base model, still frozen, still only training LoRA adapters).
    if quant_cfg.get("load_in_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_id"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=model_cfg.get("trust_remote_code", False),
            attn_implementation="flash_attention_2" if model_cfg.get("use_flash_attention_2") else None,
        )
    else:
        # Avoid `device_map=...` here: accelerate's meta-device dispatch path doesn't
        # reliably materialize weights on MPS. Load eagerly, then move with `.to()`.
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_id"],
            torch_dtype=getattr(torch, model_cfg.get("torch_dtype", "float32")),
            trust_remote_code=model_cfg.get("trust_remote_code", False),
            low_cpu_mem_usage=False,
        )
        model = model.to(model_cfg.get("device_map", "cpu"))
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )

    collator = DataCollatorForCompletionOnlyLM(RESPONSE_TEMPLATE, tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        max_steps=train_cfg.get("max_steps", -1),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        optim=train_cfg["optim"],
        max_grad_norm=train_cfg["max_grad_norm"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg["eval_steps"],
        save_strategy=train_cfg["save_strategy"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        bf16=train_cfg["bf16"],
        fp16=train_cfg["fp16"],
        report_to=train_cfg["report_to"],
        seed=train_cfg["seed"],
        use_cpu=train_cfg.get("use_cpu", False),
        push_to_hub=args.push_to_hub_repo is not None,
        hub_model_id=args.push_to_hub_repo,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        tokenizer=tokenizer,
        formatting_func=formatting_func,
        data_collator=collator,
        max_seq_length=ds_cfg["max_seq_length"],
        packing=False,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    trainer.save_model(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])
    print(f"Adapter + tokenizer saved to {train_cfg['output_dir']}")

    if args.push_to_hub_repo:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
