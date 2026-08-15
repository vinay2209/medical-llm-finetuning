"""Run inference with the base model + a trained LoRA adapter.

Usage:
    python src/inference.py \
        --config configs/qlora_mistral7b_medical.yaml \
        --adapter-path outputs/mistral7b-medqa-qlora \
        --instruction "A 60-year-old smoker presents with hemoptysis and weight loss. \
                        What is the most likely diagnosis?"

Not for clinical use — see README disclaimer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompt_utils import build_prompt, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qlora_mistral7b_medical.yaml")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--input", default="", help="Optional context/options text")
    parser.add_argument("--merge-adapter", action="store_true", help="Merge LoRA weights before generating")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    gen_cfg = config["inference"]

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)

    if quant_cfg.get("load_in_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_id"],
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        # See src/train.py for why device_map is avoided here (MPS meta-dispatch bug).
        base_model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_id"],
            torch_dtype=getattr(torch, model_cfg.get("torch_dtype", "float32")),
            low_cpu_mem_usage=False,
        )
        base_model = base_model.to(model_cfg.get("device_map", "cpu"))
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    model = model.to(base_model.device)
    if args.merge_adapter:
        model = model.merge_and_unload()
    model.eval()

    prompt = build_prompt({"instruction": args.instruction, "input": args.input})
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=gen_cfg["max_new_tokens"],
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            do_sample=gen_cfg["do_sample"],
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    print(response.strip())


if __name__ == "__main__":
    main()
