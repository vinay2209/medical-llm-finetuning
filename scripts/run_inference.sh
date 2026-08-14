#!/usr/bin/env bash
# Quick sanity-check generation against a trained adapter.
set -euo pipefail

CONFIG="${1:-configs/qlora_mistral7b_medical.yaml}"
ADAPTER_PATH="${2:-outputs/mistral7b-medqa-qlora}"
INSTRUCTION="${3:-A 45-year-old man presents with sudden crushing chest pain radiating to the left arm, diaphoresis, and nausea. What is the most likely diagnosis and immediate next step?}"

python src/inference.py \
    --config "$CONFIG" \
    --adapter-path "$ADAPTER_PATH" \
    --instruction "$INSTRUCTION"
