#!/usr/bin/env bash
# End-to-end: prepare data, then launch QLoRA fine-tuning.
# Requires a CUDA GPU (see README for VRAM guidance).
set -euo pipefail

CONFIG="${1:-configs/qlora_mistral7b_medical.yaml}"

python data/prepare_dataset.py --config "$CONFIG"
python src/train.py --config "$CONFIG"
