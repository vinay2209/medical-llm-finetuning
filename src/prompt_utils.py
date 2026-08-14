"""Prompt formatting and config loading shared by train/inference/evaluate.

Kept dependency-light (only PyYAML) so it can be unit tested without
installing torch/transformers/peft.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Must stay in sync with train.py's DataCollatorForCompletionOnlyLM response_template.
RESPONSE_TEMPLATE = "### Response:"

_WITH_INPUT = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)
_WITHOUT_INPUT = (
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)


def build_prompt(example: dict[str, Any]) -> str:
    """Render the instruction (+ optional input) half of an Alpaca-style example.

    Does not include the response/output — used for inference and eval, where
    the model must generate the response itself.
    """
    instruction = (example.get("instruction") or "").strip()
    input_text = (example.get("input") or "").strip()
    if input_text:
        return _WITH_INPUT.format(instruction=instruction, input=input_text)
    return _WITHOUT_INPUT.format(instruction=instruction)


def build_training_text(example: dict[str, Any]) -> str:
    """Render a full instruction+response example for SFT training."""
    output = (example.get("output") or "").strip()
    return build_prompt(example) + output


def formatting_func(examples: dict[str, list]) -> list[str]:
    """Batched formatting function for trl.SFTTrainer(formatting_func=...).

    `examples` is a dict of column -> list (HF `datasets` batched map format).
    """
    n = len(examples["instruction"])
    texts = []
    for i in range(n):
        row = {k: examples[k][i] for k in examples}
        texts.append(build_training_text(row))
    return texts


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)
