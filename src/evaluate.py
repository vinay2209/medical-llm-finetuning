"""Evaluate a fine-tuned adapter on the held-out test split.

Reports exact-match accuracy (after light normalization) and a softer
"reference substring found in generation" rate, and dumps all predictions
to a JSONL file for manual review. This is a starting point, not a
clinical-grade eval — see README for caveats.

Usage:
    python src/evaluate.py \
        --config configs/qlora_mistral7b_medical.yaml \
        --adapter-path outputs/mistral7b-medqa-qlora \
        --data-dir data/processed \
        --max-examples 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompt_utils import build_prompt, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qlora_mistral7b_medical.yaml")
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Path to a trained LoRA adapter. Omit to evaluate the zero-shot base model.",
    )
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--max-examples", type=int, default=200)
    parser.add_argument("--output", default="outputs/eval_predictions.jsonl")
    return parser.parse_args()


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 ]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    gen_cfg = config["inference"]

    test_ds = load_dataset(
        "json", data_files=str(Path(args.data_dir) / "test.jsonl"), split="train"
    )
    if args.max_examples:
        test_ds = test_ds.select(range(min(args.max_examples, len(test_ds))))

    tokenizer_source = args.adapter_path if args.adapter_path else model_cfg["base_model_id"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quant_cfg.get("load_in_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_id"], quantization_config=bnb_config, device_map="auto"
        )
    else:
        # See src/train.py for why device_map is avoided here (MPS meta-dispatch bug).
        base_model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_id"],
            torch_dtype=getattr(torch, model_cfg.get("torch_dtype", "float32")),
            low_cpu_mem_usage=False,
        )
        base_model = base_model.to(model_cfg.get("device_map", "cpu"))

    model = PeftModel.from_pretrained(base_model, args.adapter_path) if args.adapter_path else base_model
    model = model.to(base_model.device)
    model.eval()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exact_matches = 0
    substring_hits = 0

    with open(out_path, "w") as f:
        for example in test_ds:
            prompt = build_prompt(example)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=gen_cfg["max_new_tokens"],
                    temperature=gen_cfg["temperature"],
                    top_p=gen_cfg["top_p"],
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            generated = output_ids[0][inputs["input_ids"].shape[1]:]
            prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()
            reference = (example.get("output") or "").strip()

            norm_pred, norm_ref = normalize(prediction), normalize(reference)
            is_exact = norm_pred == norm_ref
            is_substring = norm_ref in norm_pred if norm_ref else False
            exact_matches += int(is_exact)
            substring_hits += int(is_substring)

            f.write(
                json.dumps(
                    {
                        "instruction": example.get("instruction"),
                        "input": example.get("input"),
                        "reference": reference,
                        "prediction": prediction,
                        "exact_match": is_exact,
                        "substring_hit": is_substring,
                    }
                )
                + "\n"
            )

    n = len(test_ds)
    print(f"Evaluated {n} examples")
    print(f"Exact match accuracy:      {exact_matches / n:.3%}")
    print(f"Reference-substring rate:  {substring_hits / n:.3%}")
    print(f"Predictions written to {out_path}")


if __name__ == "__main__":
    main()
